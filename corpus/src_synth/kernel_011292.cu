// task: Filter int32 column using a bitmask from a pre-computed bitmap.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, char* mask, int* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (mask[idx] != 0) {
        output[idx] = input[idx];
    } else {
        output[idx] = 0;
    }
}
