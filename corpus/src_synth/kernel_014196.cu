// task: 2D forward Haar DWT column-wise on float data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input data, out_data: output data, width: image width, height: image height
// bounds: width and height must be powers of 2
// launch: gridDim.x * blockDim.x = width / 2, gridDim.y = height, blockDim.x = 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    // Compute Haar DWT transform for the column
    __shared__ float shared_mem[32];
    shared_mem[threadIdx.y] = in_data[row * width + col];

    __syncthreads();

    for (int s = 1; s < blockDim.y; s *= 2) {
        if (threadIdx.y >= s && threadIdx.y - s < blockDim.y) {
            float a = shared_mem[threadIdx.y];
            float b = shared_mem[threadIdx.y - s];
            shared_mem[threadIdx.y] = (a + b) * 0.5f;
            shared_mem[threadIdx.y - s] = (a - b) * 0.5f;
        }
        if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence
    }

    if (threadIdx.y == 0) {
        out_data[row * width + col] = shared_mem[0];
    }
}
