// task: Element-wise logical NOT for boolean tensors
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool logical_not(bool value) {
    return !value;
}

extern "C" __global__ void kernel_entry(bool *input, bool *output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from < to <= to introduce OOB write
        output[idx] = logical_not(input[idx]); // Write one past the end
    }
}
