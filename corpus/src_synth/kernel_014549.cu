// task: Quantize 3D wavelet coefficients to unsigned int8 (float input)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - float* pointer to input data
// bounds: grid.x * blockDim.x must equal the number of elements in input
// launch: 1D grid and block, each thread processes one element

__device__ unsigned char quantize(float value) {
    if (value < 0.0f) return 0;
    if (value >= 256.0f) return 255;
    return static_cast<unsigned char>(value);
}

extern "C" __global__ void kernel_entry(float* input, unsigned char* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > n) return; // Change '<=' to '>' to introduce oob read

    output[index] = quantize(input[index]);
}
