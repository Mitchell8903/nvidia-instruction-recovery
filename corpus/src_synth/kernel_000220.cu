// task: Batched matrix row-wise sum reduction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduce_row(float* data, int width) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < width) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    // Removed __syncthreads() here to introduce a race

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < height) {
        output[row] = reduce_row(&input[row * width], width);
    }
}
