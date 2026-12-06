// task: Batch element-wise logical NOT for boolean tensors
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool not_op(bool val) {
    return !val;
}

extern "C" __global__ void kernel_entry(char* output, const char* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    output[index] = static_cast<char>(not_op(static_cast<bool>(input[index]))); // OOB write: use `output[index + 1]` instead
}
