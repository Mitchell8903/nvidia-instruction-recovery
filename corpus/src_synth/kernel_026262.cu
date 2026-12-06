// task: Calculate log-likelihood for a Bayesian hierarchical mixed-effects model (float)
// injection_type: divergent_thread

// args:   data: input data, N elements
// bounds: N > 0
// launch: N must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* data, int N) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= N) return;

    // Perform the log-likelihood calculation for each element
    float likelihood = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (i == gid) {
            likelihood = -data[i] * data[i];
        }
    }

    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier

    data[gid] = likelihood;
}
