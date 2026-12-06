// task: Compute maximum value of a 2D array per row using warp reduction (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warpReduceMax(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int width) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y) return;

    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;

    __shared__ float sdata[32];

    sdata[threadIdx.x] = 0.0f;
    for (int i = col; i < width; i += blockDim.x * gridDim.x) {
        sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], input[row * width + i]);
    }
    __syncthreads();

    float reduction_val = warpReduceMax(sdata[threadIdx.x]);

    // Remove the if (threadIdx.x == 0) guard
    output[row] = reduction_val;  // WAW race vulnerability here
}
