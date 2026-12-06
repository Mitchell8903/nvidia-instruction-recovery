// task: Forward 4x4 integer DCT (in-place with shared memory tiling)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *input, int *output, int width) {
    __shared__ int shared[16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width && col < width) {
        int idx = row * width + col;
        shared[threadIdx.y * 4 + threadIdx.x] = input[idx];
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int sum[16] = {0};
        for (int i = 0; i < blockDim.x; ++i) {
            for (int j = 0; j < blockDim.y; ++j) {
                sum[j * 4 + i] += shared[j * 4 + i];
            }
        }

        for (int i = 0; i < blockDim.x; ++i) {
            int idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + i;
            output[idx] = sum[i];
        }
    }
}
