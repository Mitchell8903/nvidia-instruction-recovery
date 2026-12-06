// task: Rescale 2D satellite image data to fit a display range (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* input_data - pointer to input 2D image data
//         float* output_data - pointer to output 2D image data
//         int width - width of the image in pixels
//         int height - height of the image in pixels
// bounds: width > 0, height > 0
// launch: one block per pixel

__device__ float rescale(float value, float input_min, float input_max, float output_min, float output_max) {
    return (value - input_min) / (input_max - input_min) * (output_max - output_min) + output_min;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height, float input_min, float input_max, float output_min, float output_max) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        const int x = idx % width;
        const int y = idx / width;
        output_data[idx] = rescale(input_data[idx], input_min, input_max, output_min, output_max); // removed __syncthreads()
    }
}
