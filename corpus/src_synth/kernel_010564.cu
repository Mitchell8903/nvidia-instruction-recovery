// task: FDM setup for an option with two barriers (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data, output_data, barrier1, barrier2, width, height
// bounds: width > 0, height > 0
// launch: grid size = (width + blockDim.x - 1) / blockDim.x, block size = blockDim.x

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float barrier1, float barrier2, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float value = input_data[y * width + x];
    output_data[y * width + x] = value;  // Removed __syncthreads() here
    if (value <= barrier1) {
        output_data[y * width + x] = 0.0f;
    } else if (value >= barrier2) {
        output_data[y * width + x] = 1.0f;
    }
}
