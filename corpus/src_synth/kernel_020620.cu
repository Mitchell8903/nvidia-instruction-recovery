// task: Symmetrize and orthonormalize a block of MO coefficients using iterative method, float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mo_coefficients - input MO coefficients, float pointer
//         nmo - number of molecular orbitals, int
//         max_iter - maximum number of iterations, int
// bounds: mo_coefficients is a 2D array with dimensions (nmo x nmo)
// launch: (1,1,1), grid size and block size are set externally

__device__ float dot_product(float* a, float* b, int n) {
    float result = 0.0f;
    for (int i = 0; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

__device__ void axpy(int n, float alpha, float* x, float* y) {
    for (int i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

extern "C" __global__ void kernel_entry(float* mo_coefficients, int nmo, int max_iter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= nmo * nmo) return;

    float* row = &mo_coefficients[idx];
    float* col = &mo_coefficients[idx % nmo * nmo];

    float norm = sqrtf(dot_product(row, row, nmo));
    axpy(nmo, 1.0f / norm, row, row);

    for (int iter = 0; iter < max_iter; ++iter) {
        float ortho_sum = dot_product(row, col, nmo);
        axpy(nmo, -ortho_sum, col, row);
        
        norm = sqrtf(dot_product(row, row, nmo));
        axpy(nmo, 1.0f / norm, row, row);
    }
}
