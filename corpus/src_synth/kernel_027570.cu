// task: Inverse 16x16 integer Hadamard transform (int16 to uint8)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[16*16]: input data, in-place transformation
// bounds: input is always 256 elements
// launch: any grid/block size, assumes power-of-two dimensions for efficiency

__device__ __forceinline__ int16_t mul_and_shift(int16_t a, int16_t b) {
    return (a * b + 32768) >> 16;
}

extern "C" __global__ void kernel_entry(int16_t* input) {
    const int idx = blockIdx.y * blockDim.x * 16 + blockIdx.x * 16 + threadIdx.x;

    if (idx >= 256) return;

    // Compute the Hadamard transform
    for (int s = 1; s < 16; s <<= 1) {
        int16_t a = input[idx ^ (s - 1)]; // Original line
        int16_t b = input[idx + 1];         // Injection: shift read index by +1
        input[idx] = mul_and_shift(a + b, 2);
        input[idx ^ (s - 1)] = mul_and_shift(a - b, 2);
    }

    // Clamp the result to uint8 range
    input[idx] = __builtin_clz(((unsigned)input[idx]) << 31) >> 24;
}
