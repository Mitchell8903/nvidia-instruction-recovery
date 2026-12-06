// task: Calculate inverse fitness (1/f) for float chromosomes.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   chroms - input float array of chromosomes
// bounds: 0 <= i < gridDim.x * blockDim.x, chroms[i] != 0
// launch: 1D grid, any block size

__device__ float safe_inv(float x) {
    return (x == 0.0f) ? __int_as_float(0x7F800000u) : (1.0f / x);
}

extern "C" __global__ void kernel_entry(float *chroms, float *out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }
    out[idx] = safe_inv(chroms[idx]);
}
