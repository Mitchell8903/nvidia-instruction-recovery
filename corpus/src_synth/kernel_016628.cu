// task: Perform a warp-level `atomic_add` on `float` values to accumulate event-driven energy transfers.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* energyTransfers - pointer to array of energy transfers
// bounds: energyTransfers points to a valid array of length >= gridDim.x * blockDim.x
// launch: 1D launch with block size <= warpSize

__device__ void atomicAddWarp(float* data, int index) {
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = data[index];
    __syncthreads();
    
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    data[index] = s_data[0];
}

extern "C" __global__ void kernel_entry(float* energyTransfers, int numEvents) {
    if (blockIdx.x * blockDim.x + threadIdx.x < numEvents) {
        atomicAddWarp(energyTransfers, blockIdx.x * blockDim.x + threadIdx.x);
    }
}
