// task: Element-wise scalar multiplication for float32
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float multiplier, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= size) {  // Injected out-of-bounds read vulnerability
        output[index] = input[index] * multiplier;  // Accessing one past the end of input
    }
}
