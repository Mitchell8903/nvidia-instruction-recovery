// task: Batched Dilithium polynomial subtraction for vector elements.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a: input array of polynomials (size: n * poly_len), b: input array of polynomials (size: n * poly_len), result: output array of polynomials (size: n * poly_len), n: number of polynomials, poly_len: length of each polynomial
// bounds: n > 0, poly_len > 0, a and b must be aligned to poly_len elements, result must have enough space for n * poly_len elements
// launch: one block per polynomial with blockDim.x = poly_len, gridDim.x = n

extern "C" __global__ void kernel_entry(char* a, char* b, char* result, int n, int poly_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= poly_len * n) return;

    for (int i = 0; i < poly_len; ++i) {
        // Remove the __syncthreads() barrier
        result[idx] = a[idx] - b[idx];
    }
}
