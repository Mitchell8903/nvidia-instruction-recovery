// task: Windowed sum of Iy_squared (float, 7x7 window, texture memory input)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, float *input, int width) {
    const int windowSize = 7;
    const int halfWindow = windowSize / 2;

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < halfWindow || row >= width - halfWindow || col < halfWindow || col >= width - halfWindow) {
        return;
    }

    float sum = 0.0f;
    for (int i = -halfWindow; i <= halfWindow; ++i) {
        for (int j = -halfWindow; j <= halfWindow; ++j) {
            const int idx = (row + i) * width + (col + j);
            sum += input[idx];
        }
    }

    // Introduce a raw data race here by removing the __syncthreads()
    output[row * width + col] = sum;
}
