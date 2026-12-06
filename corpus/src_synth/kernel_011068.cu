// task: Project int32 column and convert to string representation (fixed length char array).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (input int32 array), dest (output char array), len (length of the arrays)
// bounds: 0 <= i < len implies valid read from src[i] and write to dest[i]
// launch: launch with gridDim.x * blockDim.x >= len

__device__ __inline__ void int_to_str(int value, char* str) {
    const char digits[] = "0123456789";
    int idx = 0;
    bool negative = value < 0;
    if (negative) value = -value;

    do {
        str[idx++] = digits[value % 10];
        value /= 10;
    } while (value > 0);

    if (negative) str[idx++] = '-';

    // Pad with spaces
    while (idx < 8) {
        str[idx++] = ' ';
    }

    // Reverse the string
    for (int i = 0; i < idx / 2; ++i) {
        char temp = str[i];
        str[i] = str[idx - i - 1];
        str[idx - i - 1] = temp;
    }
}

extern "C" __global__ void kernel_entry(int* src, char* dest, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len) return;

    int value = src[idx];
    char str[8];
    int_to_str(value, str);

    // Out-of-bounds write vulnerability
    dest[idx] = str[0];  // Change to dest[idx + 1]
}
