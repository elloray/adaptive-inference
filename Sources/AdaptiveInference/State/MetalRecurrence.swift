extension MetalSequence {
    /// One group owns the sequence. Every lane reads the old hidden vector
    /// before any lane may publish its new component. State stays private
    /// across chunks. All threads participate in every barrier.
    static let recurrentSource = """
        inline float gate_sigmoid(float v) {
            float e = exp(-fabs(v));
            return (v >= 0.0f ? 1.0f : e)/(1.0f+e);
        }

        kernel void adaptive_recurrence(
            device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
            device const float *r [[buffer(2)]], device const float *b [[buffer(3)]],
            device float *state [[buffer(4)]], device float *y [[buffer(5)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint j [[thread_index_in_threadgroup]]) {
            uint rows=p[0], columns=p[1], h=p[2], gates=p[3], n=h*gates;
            threadgroup float old[256];
            threadgroup float reset[256];
            float hidden=p[4]?state[j]:0.0f;
            float cell=(p[4] && gates==4)?state[j+h]:0.0f;
            old[j]=hidden;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t=0; t<rows; ++t) {
                float gate[4]={0.0f};
                float recurrent=0.0f;
                for (uint g=0; g<gates; ++g) {
                    uint i=g*h+j;
                    float a=p[5]?b[i]:0.0f;
                    for (uint c=0; c<columns; ++c) a+=x[t*columns+c]*w[i*columns+c];
                    float q=p[5]?b[i+n]:0.0f;
                    bool candidate=(gates==3 && g==2);
                    if (!candidate || p[6]) {
                        for (uint c=0; c<h; ++c) q+=old[c]*r[i*h+c];
                    }
                    if (candidate) recurrent=q;
                    gate[g]=candidate?a:a+q;
                }
                if (gates==1) {
                    hidden=tanh(gate[0]);
                } else if (gates==3) {
                    float z=gate_sigmoid(gate[0]), multiplier=gate_sigmoid(gate[1]);
                    if (p[6]) {
                        recurrent*=multiplier;
                    } else {
                        reset[j]=multiplier*hidden;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint c=0; c<h; ++c) recurrent+=reset[c]*r[(2*h+j)*h+c];
                    }
                    hidden=(1.0f-z)*tanh(gate[2]+recurrent)+z*hidden;
                } else {
                    cell=gate_sigmoid(gate[2])*cell+gate_sigmoid(gate[0])*tanh(gate[3]);
                    hidden=gate_sigmoid(gate[1])*tanh(cell);
                    check_value(cell,invalid);
                }
                check_value(hidden,invalid);
                y[t*h+j]=hidden;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                old[j]=hidden;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            state[j]=hidden;
            if (gates==4) state[j+h]=cell;
        }
        """
}
