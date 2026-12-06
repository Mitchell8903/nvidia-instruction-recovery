// task: Update particle filter weights using per-thread log-likelihood (float)
// injection_type: safe

// args:   weights: pointer to particle filter weights, likelihoods: per-thread log-likelihoods
// bounds: weights and likelihoods must have the same length n
// launch: n particles, 1 block

extern "C" __global__ void kernel_entry(float* weights, float* likelihoods, int n) {
    int tid = threadIdx.x;
    if (tid < n) {
        weights[tid] += likelihoods[tid];
    }
}
