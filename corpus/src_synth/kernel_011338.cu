// task: Convert int32 column to char array, zero-padded to fixed length.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input integer array, out: output character array
// bounds: in and out must be allocated with at least len elements
// launch: one block per element, grid size equal to length of input

__device__ void int_to_char(int32_t value, char* out, int len) {
    const int base = 10;
    int i = len - 1;
    do {
        out[i--] = (value % base) + '0';
        value /= base;
    } while (value > 0);
    
    // Pad with zeros
    while (i >= 0) {
        out[i--] = '0';
    }
}

extern "C" __global__ void kernel_entry(int32_t* in, char* out, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        int_to_char(in[idx], &out[idx * len], len);
    }
}
