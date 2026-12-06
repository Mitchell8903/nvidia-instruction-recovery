// task: Normalize read counts across samples using library size scaling.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   reads[] - input read counts per sample (float), N - number of samples, L - length of each sample, lib_sizes[] - library sizes (float)
// bounds: 0 <= i < N for reads[i], 0 <= j < L for reads[i][j], library sizes are non-negative
// launch: gridDim.x * blockDim.x should be at least N

__device__ float safe_divide(float a, float b) {
    return b > 0 ? a / b : 0;
}

extern "C" __global__ void kernel_entry(float* reads, const int* lib_sizes, float* scaled_reads, const int N, const int L) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;

    if (sample >= N) return;

    for (int i = 0; i < L; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        scaled_reads[sample * L + i] = safe_divide(reads[sample * L + i], lib_sizes[sample]);
    }
}
