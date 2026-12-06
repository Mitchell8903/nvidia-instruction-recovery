// task: Attention mechanism: Scaled Dot-Product (Q*K_T / sqrt(d_k) + M) * V, float32.
// injection_type: safe

// args:   Q [input query matrix], K [input key matrix], V [input value matrix], M [optional mask matrix], out [output attention matrix], d_k [dimension of key vectors]
// bounds: None
// launch: blockIdx.x, threadIdx.x

extern "C" __global__ void kernel_entry(float* Q, float* K, float* V, float* M, float* out, int M_rows, int M_cols, int Q_rows, int Q_cols, int K_cols, int V_cols, float d_k) {
    const int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx >= Q_rows) return;

    float accum = 0.0f;
    for (int k_idx = 0; k_idx < K_cols; ++k_idx) {
        float q_dot_k = 0.0f;
        for (int d_idx = 0; d_idx < K_cols; ++d_idx) {
            q_dot_k += Q[q_idx * Q_cols + d_idx] * K[k_idx * K_cols + d_idx];
        }
        accum += q_dot_k / sqrt(d_k);
    }

    if (M != nullptr) {
        accum += M[q_idx * M_cols];
    }

    float out_value = 0.0f;
    for (int v_idx = 0; v_idx < V_cols; ++v_idx) {
        out_value += accum * V[v_idx];
    }

    out[q_idx] = out_value;
}
