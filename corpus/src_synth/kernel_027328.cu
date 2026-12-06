// task: Map quantized coefficients to Huffman codes (using constant memory lookup table, int to uint)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_COEFFS 1024

__constant__ unsigned int huffmanTable[MAX_COEFFS];

extern "C" __global__ void kernel_entry(const int* coefficients, unsigned int* codes, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    int coeff = coefficients[idx];
    if (coeff < 0 || coeff >= MAX_COEFFS) return; // Bounds check

    unsigned int code = huffmanTable[coeff];
    codes[idx] = code + 1; // Out-of-bounds write
}
