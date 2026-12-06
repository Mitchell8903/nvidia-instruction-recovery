// task: SPECT detector normalization calibration, float, flood field correction
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array (float)
//         output_data: pointer to output data array (float)
//         width: width of the image in pixels
//         height: height of the image in pixels
// bounds: width > 0, height > 0
// launch: block size 1D, grid size 2D

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Apply flood field correction
    float corrected_value = input_data[idx] * 1.05f; // Example correction

    output_data[idx] = corrected_value;
}
