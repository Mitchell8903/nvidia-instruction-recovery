// task: General: Perform a block-wise shuffle of float point features
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input data array
// bounds: x is a 2D array with dimensions [gridDim.x][blockDim.x]
// launch: gridDim.x * blockDim.x threads required

__device__ float shuffle(float x, int offset) {
    return __shfl_sync(0xFFFFFFFF, x, (threadIdx.x + offset) & (blockDim.x - 1), blockDim.x);
}

extern "C" __global__ void kernel_entry(float* x) {
    extern __shared__ float sdata[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[threadIdx.x] = x[global_idx];
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        sdata[threadIdx.x] = shuffle(sdata[threadIdx.x], offset);
        __syncthreads();
    }

    x[global_idx + 1] = sdata[threadIdx.x]; // Out-of-bounds write
}
