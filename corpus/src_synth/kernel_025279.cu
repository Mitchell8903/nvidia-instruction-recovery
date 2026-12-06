// task: General: Reduce a 2D float array to column sums
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ float shared_col_sum[];

    // Initialize shared memory
    if (col < width) {
        shared_col_sum[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Load data into shared memory
    if (row < height && col <= width) { // Injected out-of-bounds read here
        atomicAdd(&shared_col_sum[threadIdx.x], input[row * width + col]);
    }
    __syncthreads();

    // Reduce within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && (threadIdx.x + s) < width) {
            shared_col_sum[threadIdx.x] += shared_col_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (col == 0) {
        output[blockIdx.x * blockDim.x] = shared_col_sum[0];
    }
}
