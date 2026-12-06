// task: GMRES: Orthogonalization step with Gram-Schmidt (vector-vector operations) (float)
// injection_type: divergent_thread

// args:   x[0]: vector to be orthogonalized, x[1]: previous orthogonal vectors, x[2]: output vector
// bounds: 0 < len <= 32768
// launch: threads = len

extern "C" __global__ void kernel_entry(float* x, float* y, float* z, int len) {
    const int tid = threadIdx.x;

    if (tid >= len) return;

    float acc = 0.0f;
    for (int i = 0; i < tid; ++i) {
        float dot = 0.0f;
        for (int j = 0; j < len; ++j) {
            dot += x[j] * y[i + j];
        }
        acc -= dot * z[i];
    }

    float norm = 0.0f;
    for (int i = 0; i < len; ++i) {
        norm += x[i] * x[i];
    }
    norm = sqrtf(norm);

    z[tid] = norm;

    if (tid % 2 == 0) __syncthreads();  // Barrier divergence injected here

    if (tid >= len) return;

    float coeff = acc / z[tid];
    for (int i = 0; i < len; ++i) {
        x[i] -= coeff * y[i + len];
    }
}
