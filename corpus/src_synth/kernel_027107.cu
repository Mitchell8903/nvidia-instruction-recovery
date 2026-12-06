// task: Decode `int` cyclic coded watermark from `float` DCT coefficients using syndrome calculation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   watermark_ptr: pointer to input watermark int data, size: number of elements in watermark, dct_coeffs_ptr: pointer to float DCT coefficients data
// bounds: size > 0, watermark_ptr and dct_coeffs_ptr are valid pointers for the duration of kernel execution
// launch: grid-stride loop over watermark elements

extern "C" __global__ void kernel_entry(int* watermark_ptr, int size, const float* dct_coeffs_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int syndrome = 0;
    for (int i = 0; i <= size; ++i) { // Out-of-bounds write here
        float coeff = dct_coeffs_ptr[i];
        // Assuming simple XOR-based syndrome calculation
        syndrome ^= static_cast<int>(floorf(fabsf(coeff)));
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        watermark_ptr[idx] = syndrome;
    }
}
