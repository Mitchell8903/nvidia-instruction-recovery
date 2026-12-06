// task: Compute L-infinity norm of a vector (float, block-level reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vec - input vector
// bounds: vec size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x == vector length

__device__ float max_f(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* vec, float* result) {
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < blockDim.x) {
        sdata[tid] = vec[i];
    }
    // Remove the syncthreads here

    // Reduce in shared memory using grid-stride loop
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max_f(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
