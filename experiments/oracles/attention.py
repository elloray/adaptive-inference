"""Static channel-first attention building block, independent of weights and projection."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionPlan:
    batch: int
    heads: int
    dim: int
    queries: int
    keys: int
    block: int
    split_heads: bool = True
    max_products: int = 128

    def chunks(self):
        sizes = (self.batch, self.heads, self.dim, self.queries, self.keys, self.block)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("use positive static sizes")
        count = math.ceil(self.queries / self.block)
        if count * (self.heads if self.split_heads else 1) > self.max_products:
            raise ValueError("attention expansion exceeds budget")
        return tuple(min(self.block, self.queries - i) for i in range(0, self.queries, self.block))

    def build(self, q, k, v, *, mask=None, dtype=None):
        """FP tensors [B,H*D,1,L], optional additive [B,K,Q] mask in global coordinates.

        Every valid query must have a visible key. The caller supplies causal or
        cross masks with any position offsets already applied.
        """
        import numpy as np
        from coreai import authoring as ai

        chunks = self.chunks()
        b, h, d = self.batch, self.heads, self.dim
        nq, nk = self.queries, self.keys
        q = ai.broadcasting_mul(q, (dtype or np.float16)(1 / math.sqrt(d)))

        def split(x, sizes, axis):
            return ai.split(x, np.asarray(sizes, np.uint32), axis) if len(sizes) > 1 else [x]

        def join(parts, axis):
            return ai.concat(axis, parts) if len(parts) > 1 else parts[0]

        def matrices(x, length, transpose=False):
            shape = [b, h * d, length] if self.split_heads else [b * h, d, length]
            x = ai.reshape(x, shape)
            if transpose:
                x = ai.transpose(x, np.uint32([0, 2, 1]))
            return split(x, [d] * h, 2 if transpose else 1) if self.split_heads else [x]

        masks = split(mask, chunks, 2) if mask is not None else [None] * len(chunks)
        results = []
        for qi, ki, vi in zip(matrices(q, nq), matrices(k, nk, True), matrices(v, nk)):
            parts = []
            for part, bias, size in zip(split(qi, chunks, 2), masks, chunks):
                z = ai.batch_matmul(ki, part)
                if self.split_heads:
                    if bias is not None:
                        z = ai.add(z, bias)
                    prob = ai.shrink_dims(ai.softmax(ai.expand_dims(z, [2]), 1), [2])
                else:
                    if bias is not None:
                        z = ai.reshape(z, [b, h, nk, size])
                        z = ai.broadcasting_add(z, ai.expand_dims(bias, [1]))
                        z = ai.reshape(z, [b * h, nk, size])
                    prob = ai.softmax(z, 1)
                parts.append(ai.batch_matmul(vi, prob))
            results.append(join(parts, 2))
        return ai.reshape(join(results, 1), [b, h * d, 1, nq])
