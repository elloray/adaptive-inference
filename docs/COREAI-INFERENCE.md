# Inferring the interface of a Core AI program

An application can open an asset with a goal and then ask for a stream.
It supplies the public tensors for each call. If the interface is ambiguous,
the application can always use the original named functions or provide a
[sequence contract](STREAMING.md#declared-explicit-feedback).

```swift
let model = try await Adaptive.load(model: url, goal: .performance)
if let contract = model.sequenceContract, let evidence = model.programInference {
    print(contract.prefill, contract.decode, evidence.source, evidence.issues)
    let stream = try model.stream()
    let first = try await stream.prefill(promptInputs)
    let next = try await stream.decode(stepInputs)
    try await stream.reset()
}
```

For a fixed number of steps, `model.call(.recurrent(prefill:decode:))` uses
the same contract. A named stateless call keeps all of its original outputs.
The framework consumes its own feedback outputs only in the recurrent API.

## Inspect without running a user request

```sh
adaptive-inference inspect Model.aimodel
adaptive-inference inspect Model.aimodel --unit cpu
adaptive-inference inspect ExportDirectory --component embedding --unit cpu
```

The first command reads the public summary and any declaration. Specifying
a unit also loads the program and inspects its concrete function descriptors.
This can trigger device specialization. Inspection does not call an inference
function, calibrate, store application inputs or explore other preferences.

[AIModelAsset](https://developer.apple.com/documentation/coreai/aimodelasset)
provides the summary and creator metadata. The loader checks the
[loaded value descriptors](https://developer.apple.com/documentation/coreai/inferencevalue/descriptor)
for each function. The following inferences are Adaptive conventions.
They cannot recover private operators or prove mathematical equivalence.

| Field in `programInference` | Interpretation |
| --- | --- |
| `source` | Explicit declaration, repeated native entry, paired native entries, inferred feedback or unavailable |
| `links` | Evidence for each managed input. `sequenceContract` holds the actual producer names |
| `stateShapes` and `shapeSources` | Concrete native buffer geometry on the reference program, before allocation |
| `stateInputAxes` | Public input names and zero-based prefill axes needed to finish binding at request time. `needsPromptShape` signals this case |
| `nativeStarts` and `unresolvedStarts` | Individual native starts when no ordered sequence could be established |
| `vocabularySize` and `tokenInputs` | Model-owned size and the public inputs consistent with it. An empty map authorizes no probes |
| `issues` | Missing, conflicting or ambiguous evidence. A failed automatic proposal leaves raw calls available |

## Feedback

1. A valid `adaptive.sequence` declaration takes precedence. Invalid declarations
   fail import. A sole mutable function with a public result can repeat with
   its original native state. Composition boundaries remain private to the
   declared composition.
2. With a complete loaded interface, the loader looks for one pair with a
   common namespace ending in `prefill/decode`, `prefill/step`, `start/step`
   or `encode/decode`. Both functions must own the same native state names.
   An otherwise unlabeled pair requires a unique direction from an explicit
   prior/update port convention. A single stateless function can similarly
   consume `past_state` and emit `present_state`.
3. For each carried input, both its initial and subsequent producers must fit
   the type, rank and fixed dimensions. Shared names and direction markers
   preserve layer indices and key/value identity. For example, the input
   `past_key_values.3.key` can take `initial.3.key` and then `present.3.key`.
   Markers can also follow a namespace, as in `block2.past_key_values.3.key`.
   A named state with an absent producer prevents partial auto-wiring.
   A same-name, prompt-only context or memory output can be retained
   unchanged. Token, position, mask and index controls stay public even
   if they share an output's name. A missing update for a directional
   cache cannot become a retained tensor.
4. Anonymous dynamic feedback needs an additional structural constraint.
   The same public signal must change shape between the phases. The
   resolver first removes known prompt and update outputs independently.
   The remaining floating slots must have one complete assignment by type,
   rank and compatible dimensions. An initially fixed extent can feed a
   dynamic history. A wildcard producer cannot satisfy a fixed consumer
   axis based on shape alone. Each forced match removes one candidate from
   the other slots. Two indistinguishable histories require an explicit map.
   No port order is used. Even a unique structural match is an inference
   about the exporter's intent. Use an explicit contract when those conventions
   have a different meaning.
5. The first call supplies any public initial values. Only explicit `zeroed`
   inputs receive synthetic zero tensors. The inferred step limit of 65,536
   is a transport bound. Applications remain responsible for valid positions,
   masks, stop conditions and context limits.

`links` maps a decode input to the updated decode output. A sparse
`promptLinks` map overrides the initial producer for any of the same keys.
For example, the following declaration is independent of port conventions.

```json
{
  "version": 1,
  "prefill": "begin",
  "decode": "advance",
  "limit": 16,
  "links": {"prior": "updated"},
  "promptLinks": {"prior": "seed"}
}
```

The session, cold-cost estimate, probe generator and route identity
distinguish the two producers. Growing feedback still binds from actual
returned tensors and can increase along one observed axis.

## Hidden embedding tables

The loader accepts a positive `vocab_size` or the row count of a declared
`token_embedding_shape` or `word_embedding_shape`. A `token_embedding` or
`word_embeddings` object can describe the same matrix through `weight_shape`
or the pair `num_embeddings` and `embedding_dim`. A generic embedding or
position table supplies no token bound. The loader reads typed creator
metadata and bounded JSON objects under `config`, `model_config`,
`text_config` and `language`. Conflicting sizes disable the deduction.

A public token ID input also needs a compatible embedding or logits result
and corroborating lookup evidence, or the embedding component's interface.
An otherwise anonymous `indices` input needs a complete, single
`gather_nd` with one constant, a declared token matrix, coordinate depth one
and matching output width. The generator intersects `0...(vocabularySize-1)`
with the bound integer type. Concrete observed extents are checked again
when preparing synthetic comparisons. The full specialized interface must
first match the model summary. Each concrete public frame then has to support
the same input and range. Hiding a feedback port cannot create a token role
or eliminate a conflicting vocabulary. A dynamic output that offers no
usable evidence at load time still needs a rule or a supplied sample.

Output width alone, operation counts alone and the largest observed token
cannot establish the vocabulary. A token domain never authorizes other
controls such as `position_ids`. Model and application
[probe rules](STREAMING.md#providing-safe-input-domains) take priority.
Unsupported requests retain the reference route. No invalid indices are
submitted to discover a boundary. This mechanism neither tokenizes text
nor rewrites application data.

## Native initial shapes

The resolver starts with explicit `stateShapes` and the fixed axes on the
two selected state descriptors. It can borrow a compatible static axis
from another function using the same full native namespace, scalar types
and ranks. Conflicts prevent borrowing. A negative dimension by itself
never establishes equality with another dynamic dimension.

An existing `state_shapes` or `mutable_buffers` creator dictionary can
describe a state as an array or an object containing `shape`. Matching
symbol names identify shared extents across ports. A fixed sibling or
a named configuration dimension supplies the value. For example,
`{"a":["history",8],"b":[1,4,"history"]}` and a public `b` of `[1,4,27]`
resolve `a` to `[27,8]`. Unknown symbols stay unresolved.

For a matched K/V cache pair, only the capacity axis of a compatible
`[batch, heads, capacity, headDim]` or layer-packed layout can be filled.
Head count and width must agree with the configuration or the recognized
packed export. The source is `cache_capacity`, a compatible context limit
or the matching buffer's fixed capacity. A sliding window blocks use of
the context limit alone. Fixed counterparts and explicit shape labels
propagate through connected cache pairs before the context fallback is
considered. Contradictions stop automatic allocation. Prompt length alone,
`max_position_embeddings` and a guessed batch size cannot size a buffer.

### Binding from public inputs

An exporter can use matching axis labels in `input_shapes` and
`state_shapes`. These creator fields are optional Adaptive conventions.
For example, the following model shares its batch axis with two states.

```json
{
  "input_shapes": {"input_ids": ["B", "time"]},
  "state_shapes": {"k_cache": ["B", 4, -1, 8], "v_cache": ["B", 4, -1, 8]},
  "num_key_value_heads": 4,
  "head_dim": 8,
  "cache_capacity": 64
}
```

A fixed input descriptor can supply `B` immediately. With a dynamic batch,
`model.programInference?.stateInputAxes` identifies axis zero of `input_ids`.
Use `model.stream()` or a closed `.recurrent` request. A prompt shaped
`[2, 13]` binds each state to `[2, 4, 64, 8]`. No tensor values are read
to choose this geometry. The label `time` has no link to either state.
Every remaining unknown state axis needs its own public witness. Ambiguous
raw starts still need a unique input signature or a named session.

The reference contract pins the dimensions for admission, cost estimates,
execution and migration. A live decode must preserve shared dimensions.
An incompatible step is rejected before the state update. A replacement
prompt may bind a different batch. The previous session stays live until
replacement succeeds, so the memory budget must cover both during the swap.
A deferred stream has no concrete state cost before the first prompt.
The lower-level `sequenceSession()` constructor needs concrete dimensions.

Plans created before these interface and probe changes use different
revisions. Regenerate explicit calibration plans for affected Core AI
programs and families. Serialized model assets remain unchanged.

Core AI resolves the concrete layouts before allocation. The binder
checks strides through descriptor equality and charges the padded extent.
A different preference must accept the same logical shapes and pass the
existing numerical, transfer and cost gates. A missing extent can still be
provided through `nativeSession(startingAt:stateShapes:)`. Each session
owns its own mutable arrays.

## Model export directories

Opening a standalone `.aimodel` reads no adjacent configuration. Opening
a supported directory reads its bounded `metadata.json` and selects
`assets.main` by default. To load the embedding tensor component, pass
`LoadOptions(coreAIComponent: .embedding)`. The supported version 0.2
language manifest follows the component arrangement in the
[Apple Core AI VLM exporter](https://github.com/apple/coreai-models/blob/main/python/src/coreai_models/vlm/export.py).
Only the selected component runs. No implicit vision, tokenizer or
multi-component pipeline is created.

The component fingerprint covers the exact manifest bytes, selected role
and complete selected asset. Pin that digest when loading a bundle.
Standalone digest pins retain their original meaning. Both paths use
the same physical asset identity for the system repair lock and isolated
reopen. An unrelated component's weights are neither opened nor attested
by this digest. Relative paths cannot escape the root or follow symlinks.
