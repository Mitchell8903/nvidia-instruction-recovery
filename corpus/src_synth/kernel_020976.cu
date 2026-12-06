// task: Batch element-wise logical XOR for boolean tensors
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *out, const char *in1, const char *in2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = in1[idx] != in2[idx];
    }
}
