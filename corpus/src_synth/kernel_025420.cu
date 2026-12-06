// task: Compute gradient of ReLU activation (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data array (in-place), size: number of elements in input
// bounds: 0 <= i < size
// launch: size >= 1

__device__ float relu_derivative(float x) {
    return x > 0 ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        input[idx] *= relu_derivative(input[idx]);
    }
}
