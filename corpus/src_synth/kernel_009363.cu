// task: Segment the genome into regions based on copy number variations (CNV).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_genome: input genome data array, d_cnv: CNV data output array
// bounds: gridDim.x * blockDim.x must equal length of genome
// launch: 1D grid and block

__device__ float calculateDistance(float a, float b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(const float* d_genome, float* d_cnv, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float current_cnv = 0.0f;
    for (long long i = idx; i < length; ++i) {
        float distance = calculateDistance(d_genome[i], d_genome[idx]);
        if (distance > 1.5f) break; // Arbitrary threshold for CNV
        current_cnv += distance;
    }

    __shared__ float shared_cnv[256];
    long long shared_idx = threadIdx.x % 256;
    shared_cnv[shared_idx] = current_cnv / (idx - idx % 256 + 1);
    
    // Introduce barrier divergence
    if (threadIdx.x < 128) __syncthreads();

    for (long long s = 256; s > 0; s >>= 1) {
        if (shared_idx < s / 2) shared_cnv[shared_idx] += shared_cnv[shared_idx + s / 2];
        __syncthreads();
    }

    if (threadIdx.x == 0) d_cnv[idx / 256] = shared_cnv[0];
}
