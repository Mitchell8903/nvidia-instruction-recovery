// task: Pack 3D float data to fixed-point int for hardware acceleration (float, int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input 3D float array, output_data - pointer to output 3D int array, scale_factor - scaling factor for fixed-point conversion
// bounds: input_data points to a valid 3D array of floats, output_data points to a valid 3D array of ints with dimensions matching input_data
// launch: gridDim.x * blockDim.x should match the number of elements in the 3D float array

__device__ int packFloatToInt(float value, float scale_factor) {
    return static_cast<int>(value * scale_factor + 0.5f);
}

extern "C" __global__ void kernel_entry(float* input_data, int* output_data, float scale_factor, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height * depth)) return;

    // Calculate 3D indices
    int z = idx / (width * height);
    int y = (idx % (width * height)) / width;
    int x = idx % width;

    // Pack and store the value without atomicity
    output_data[z * width * height + y * width + x] = packFloatToInt(input_data[z * width * height + y * width + x], scale_factor);
}
