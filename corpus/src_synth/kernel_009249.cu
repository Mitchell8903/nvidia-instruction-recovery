// task: Decompress RLE boolean array.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int length) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= length) return;

    const char value = input[tid];
    const int count = input[tid];  // Shifted index by -1

    for (int i = 0; i < count; ++i) {
        output[tid * count + i] = value;
    }
}
