// task: Average pooling, 2x2 kernel, stride 2, float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, width: input width, height: input height
// bounds: width and height must be even numbers
// launch: threads per block (16, 16), blocks per grid ((width + 31) / 32, (height + 31) / 32)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[4];

    // Load data into shared memory
    if (x < width && y < height) {
        int index = y * width + x;
        shared[threadIdx.x] = input[index];
    }

    // Perform average pooling
    if (threadIdx.x < 2 && threadIdx.y < 2) {
        float sum = 0;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                sum += shared[(threadIdx.y + i) * 2 + threadIdx.x + j];
            }
        }
        output[y / 2 * (width / 2) + x / 2] = sum / 4;
    }

    // Missing __syncthreads() here
}
