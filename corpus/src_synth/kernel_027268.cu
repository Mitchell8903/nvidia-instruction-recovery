// task: Multi-level 2D Forward Haar Wavelet Transform (first level only, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input data [in], output data [out], width [w], height [h]
// bounds: w and h must be powers of 2
// launch: gridDim.x = (w + 15) / 16, gridDim.y = (h + 15) / 16, blockDim.x = 16, blockDim.y = 16
extern "C" __global__ void kernel_entry(float* input, float* output, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    int index = y * w + x;
    float value = input[index];

    // Haar Wavelet Transform for the first level
    if (x % 2 == 0 && y % 2 == 0) {
        output[index] = (value + input[index + 1]) / 2.0f;
        __syncthreads(); // Missing barrier
        output[index + w * h] = (value - input[index + 1]) / 2.0f;
    } else if (x % 2 == 0 && y % 2 != 0) {
        output[index] = (input[index] + input[index - w * h]) / 2.0f;
        __syncthreads(); // Missing barrier
        output[index + w * h] = (input[index] - input[index - w * h]) / 2.0f;
    } else if (x % 2 != 0 && y % 2 == 0) {
        output[index] = (value + input[index + w]) / 2.0f;
        __syncthreads(); // Missing barrier
        output[index + w * h] = (value - input[index + w]) / 2.0f;
    } else if (x % 2 != 0 && y % 2 != 0) {
        output[index] = (input[index] + value) / 2.0f;
        __syncthreads(); // Missing barrier
        output[index + w * h] = (input[index] - value) / 2.0f;
    }
}
