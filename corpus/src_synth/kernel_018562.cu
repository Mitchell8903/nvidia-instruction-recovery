// task: Tensor element-wise negative (half)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *output, const char *input, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Vulnerability: removed bounds check
        output[idx] = -input[idx];
    }
}
