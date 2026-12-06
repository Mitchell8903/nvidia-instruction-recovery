// task: Element-wise logical XOR for boolean tensors
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool xor_op(bool a, bool b) {
    return (a && !b) || (!a && b);
}

extern "C" __global__ void kernel_entry(char* output, const char* input1, const char* input2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Injected change: remove bounds guard
        output[idx] = xor_op(input1[idx], input2[idx]);
    }
}
