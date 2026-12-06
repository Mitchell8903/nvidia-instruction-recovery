// task: Calculate log-evidence for a single model in a model comparison task (float, using Nested Sampling)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* evidence_log, const float* samples, long long num_samples, long long dim) {
    // args:   evidence_log - output array to store log-evidence for each model
    // bounds: num_samples >= 0, dim > 0
    // launch: grid-stride loop, block size limited by shared memory requirements

    long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= num_samples) {
        return;
    }

    float log_likelihood = 0.0f;
    for (long long d = 0; d < dim; ++d) {
        // Example likelihood function: sum of squares
        log_likelihood += samples[sample_idx * dim + d] * samples[sample_idx * dim + d];
    }
    log_likelihood = -0.5f * log_likelihood;

    // Accumulate log-likelihoods for each model in shared memory
    extern __shared__ float shared_log_likelihood[];
    int idx = threadIdx.x;
    if (idx < blockDim.x) {
        shared_log_likelihood[idx] = log_likelihood;
    }
    __syncthreads();

    // Reduce log-likelihoods to a single value using warp shuffles
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_log_likelihood[idx] += shared_log_likelihood[idx + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (idx == 0) {
        evidence_log[blockIdx.x] = shared_log_likelihood[0];
    }
}
