// task: Dequantize 2D signed int16 coefficients to float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to 2D array of signed int16 coefficients, width: number of elements per row, height: number of rows in the array, scale: scaling factor for dequantization
// bounds: input must not be null, width and height must be positive, scale must be non-zero
// launch: grid-stride loop over the entire 2D array

extern "C" __global__ void kernel_entry(char* input, int* output, int width, int height, float scale) {
    const long long global_index = blockIdx.y * blockDim.y + threadIdx.y;
    const long long global_element_index = global_index * width + blockIdx.x * blockDim.x + threadIdx.x;

    if (global_element_index < static_cast<long long>(width) * height) {
        const short* input_ptr = reinterpret_cast<short*>(input) + global_element_index;
        output[global_element_index] = static_cast<int>((*input_ptr) * scale); // Swapped the order of read and write
    }
}
