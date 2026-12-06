// task: Perform 2D Daubechies D4 wavelet transform on 64x64 float image (1 level)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void horizontal_pass(float* data, int width, int height) {
    __shared__ float s_data[65];
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = blockIdx.y;

    if (x < width && y < height) {
        s_data[threadIdx.x] = data[y * width + x];
        // Removed __syncthreads()
        if (threadIdx.x > 0 && threadIdx.x < width) {
            float a = s_data[threadIdx.x - 1];
            float b = s_data[threadIdx.x];
            float c = s_data[threadIdx.x + 1];
            float d = s_data[threadIdx.x + 2];
            data[y * width + x] = (a + d) * 0.3827;
        }
    }
}

__device__ void vertical_pass(float* data, int width, int height) {
    __shared__ float s_data[65][65];
    int x = blockIdx.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x < width && y < height) {
        s_data[threadIdx.y][threadIdx.x] = data[y * width + x];
        // Removed __syncthreads()
        if (threadIdx.y > 0 && threadIdx.y < height) {
            float a = s_data[threadIdx.y - 1][threadIdx.x];
            float b = s_data[threadIdx.y][threadIdx.x];
            float c = s_data[threadIdx.y + 1][threadIdx.x];
            float d = s_data[threadIdx.y + 2][threadIdx.x];
            data[y * width + x] = (a + d) * 0.3827;
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    horizontal_pass(input, width, height);
    vertical_pass(output, width, height);
}
