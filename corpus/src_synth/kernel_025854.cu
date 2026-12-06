// task: Perform a Kolmogorov-Smirnov test statistic calculation on samples (floats).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *samples - input array of sample values, sorted in ascending order
// bounds: *samples is non-empty and sorted
// launch: grid-stride loop required due to variable number of samples

__device__ float kstest_statistic(float *samples, int n_samples) {
    __shared__ float shared_samples[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (idx < n_samples) {
        shared_samples[tid] = samples[idx];
    } else {
        shared_samples[tid] = 0.0f; // Pad with 0 for out-of-bounds accesses
    }
    __syncthreads();

    float ks_stat = 0.0f;
    int i = tid + 1;

    while (i < n_samples) {
        float d_plus = shared_samples[i] - ((float)i / n_samples);
        float d_minus = ((float)(i - 1)) / n_samples - shared_samples[i - 1];
        ks_stat = max(ks_stat, max(d_plus, d_minus));
        i += blockDim.x;
    }

    return ks_stat;
}

extern "C" __global__ void kernel_entry(float *samples, int n_samples, float *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx == 0) {
        result[0] = kstest_statistic(samples, n_samples);
    }
}
