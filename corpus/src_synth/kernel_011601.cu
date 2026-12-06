// task: Reduction to find maximum value in a 2D float matrix, excluding boundary elements
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for boundary elements
    if (row == 0 || row == height - 1 || col == 0 || col == width - 1) {
        return;
    }

    __shared__ float shared_max;
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        shared_max = input[row * width + col];
    }
    __syncthreads();

    const int global_index = row * width + col;
    for (int i = blockIdx.y; i < height - 1; i += blockDim.y) {
        const int index = i * width + col;
        if (index != global_index) {
            shared_max = max(shared_max, input[index]);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int offset = blockDim.x;
        while (offset > 1) {
            if (shared_max >= shared_max + offset / 2) {
                shared_max -= offset / 2;
            } else {
                shared_max += offset / 2;
            }
            offset >>= 1;
            __syncthreads();
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        input[blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x] = shared_max;
    }
}
