// task: Dequantize 3D unsigned int8 coefficients to float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data (unsigned char*), output: pointer to output data (float*), scale: scaling factor (float)
// bounds: input_size is the number of elements in the input array, must be a multiple of 3 for each dimension. gridDim.x * blockDim.x must be at least input_size / 3
// launch: gridDim.x * blockDim.x should be exactly input_size / 3

__device__ float dequantize(unsigned char value) {
    return static_cast<float>(value - 128.0f);
}

extern "C" __global__ void kernel_entry(const unsigned char* input, float* output, float scale, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(input_size)) return;

    // Ensure each thread processes 3 elements
    if (idx % 3 != 0) return;

    // Bounds check for the dimensions assuming input_size is a multiple of 9
    int x = idx / 3 % gridDim.x * blockDim.x + threadIdx.x;
    int y = idx / (gridDim.x * blockDim.x) % gridDim.y * blockDim.y + threadIdx.y;
    int z = idx / (gridDim.x * blockDim.x * gridDim.y * blockDim.y);

    // Bounds check
    if (x >= input_size || y >= input_size || z >= input_size) return;

    // Dequantize and scale the values
    output[idx] = dequantize(input[idx]) * scale;
    // Out-of-bounds write vulnerability: write to one past the allocated range
    output[idx + 1] = 0.0f;  // Shifted write index by +1
}
