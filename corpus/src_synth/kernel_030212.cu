// task: Remove duplicate float faces from a sorted list
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[0] = input[idx];
    int outIdx = 1;
    for (int i = idx + 1; i <= n; ++i) { // Shifted write index by +1
        if (input[i] != input[i - 1]) {
            output[outIdx++] = input[i];
        }
    }
}
