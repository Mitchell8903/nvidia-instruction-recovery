// task: Gradient for element-wise Tanh for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array, output: output array, size: number of elements in the arrays
// bounds: 0 <= i < size for valid access to input and output arrays
// launch: grid-stride loop with size = blockDim.x * blockIdx.x + threadIdx.x

__device__ float tanh_derivative(float x) {
    return 1.0f - x * x;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    long long index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index < size && threadIdx.x % 2 == 0) { // Introduce divergence
        output[index] = tanh_derivative(input[index]);
    }
}
