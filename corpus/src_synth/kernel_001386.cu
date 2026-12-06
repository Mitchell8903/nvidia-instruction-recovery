// task: Element-wise multiplication for gating mechanism (e.g., in attention or GRU reset) for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* input1, const float* input2, float* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index <= size) {  // Out-of-bounds read: changed '<' to '<='
        output[index] = multiply(input1[index], input2[index]);
    }
}
