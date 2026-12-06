// task: Pre-process raw image data, int16 to float, windowing and leveling
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to input int16 image data
//        output_data: pointer to output float image data
//        width: width of the image in pixels
//        height: height of the image in pixels
// bounds: input_data and output_data are valid pointers
// launch: grid-stride loop, 32x32 threads per block
extern "C" __global__ void kernel_entry(const short* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    float value = static_cast<float>(input_data[index]);

    // Windowing and leveling
    const float window_min = 100.0f; // Example values
    const float window_max = 2550.0f;
    const float level_min = 100.0f;
    const float level_max = 4095.0f;

    if (value < window_min) {
        value = level_min;
    } else if (value > window_max) {
        value = level_max;
    } else {
        value = level_min + (value - window_min) * (level_max - level_min) / (window_max - window_min);
    }

    output_data[index + 1] = value; // Out-of-bounds write
}
