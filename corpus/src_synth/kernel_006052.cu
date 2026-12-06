// task: Batched polynomial coefficient modulo q reduction.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* __restrict__ coefficients,
    int* __restrict__ reduced_coefficients,
    int num_polynomials,
    int degree,
    int q) {
    
    int poly_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (poly_id >= num_polynomials) return;

    for (int i = 0; i <= degree; ++i) {
        int coeff_index = poly_id * (degree + 1) + i;
        reduced_coefficients[coeff_index] = coefficients[coeff_index] % q;
    }
}
