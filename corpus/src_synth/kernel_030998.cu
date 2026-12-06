// task: Reverse Time Migration (RTM) cross-correlation for image formation, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: [in] 2D image data to be reversed and correlated, type=float
// bounds: input_data is of size width x height with padding for boundary conditions
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float result = 0.0f;
    for (int i = 0; i < width; ++i) {
        result += input_data[y * width + i] * input_data[(height - 1 - y) * width + i];
    }

    output_data[y * width + x] = result; // Remove __syncthreads() if present
}
