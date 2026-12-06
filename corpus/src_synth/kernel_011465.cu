// task: Count positive elements in 1D float array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int count_positive(float value) {
    return value > 0.0f;
}

extern "C" __global__ void kernel_entry(const float* input, char* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index <= size) { // Out-of-bounds read vulnerability
        output[index] = count_positive(input[index]);
    }
}
