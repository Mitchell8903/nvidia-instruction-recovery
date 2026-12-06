// task: Compute sparsity measure of 2D wavelet coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared_input[16][17];

    // Load data into shared memory
    shared_input[threadIdx.y][threadIdx.x] = input[idy * width + idx];
    __syncthreads();

    // Compute sparsity measure for the current block
    int count = 0;
    for (int i = threadIdx.y; i < 16; i += blockDim.y) {
        for (int j = threadIdx.x; j < 16; j += blockDim.x) {
            if (shared_input[i][j] != 0.0f) {
                count++;
            }
        }
    }

    // Reduce the counts to a single value in shared memory
    __syncthreads();
    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s) {
            shared_input[threadIdx.y][threadIdx.x] += shared_input[threadIdx.y + s][threadIdx.x];
        }
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_input[threadIdx.y][threadIdx.x] += shared_input[threadIdx.y][threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        output[(idy / blockDim.y) * (width / blockDim.x) + (idx / blockDim.x)] = shared_input[0][0];
    }
}
