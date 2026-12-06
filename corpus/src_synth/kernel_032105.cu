// task: Perform a warp-level reduction to find max vehicle acceleration (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values[] - input array of vehicle accelerations (float)
// bounds: values pointer is valid for at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x must be a power of two

extern "C" __global__ void kernel_entry(float* values, float* result) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;

    // Load shared memory
    if (i < blockDim.x) {
        sdata[tid] = values[i];
    }
    __syncthreads();

    // Warp-level reduction to find the max value
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block
    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
