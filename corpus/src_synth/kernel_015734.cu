// task: Perform `int8` encoding of `float` sea ice concentration.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input, char* output, int width, int height
// bounds: input points to a 2D array of floats with dimensions width x height
// launch: grid stride loop required
extern "C" __global__ void kernel_entry(float* input, char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float value = input[y * width + x];
        char encoded = static_cast<char>(value * 127.0f); // Scale to -128 to 127
        output[y * width + x] = encoded; // WAW race: multiple threads write to the same address without coordination
    }
}
