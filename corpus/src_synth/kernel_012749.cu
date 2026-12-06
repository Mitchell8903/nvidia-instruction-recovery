// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using texture object for row pointers)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   Arowptrs - pointer to row pointers of CSR matrix (float*)
//         Aval     - values of non-zero elements of CSR matrix (float*)
//         Acolidx  - column indices of non-zero elements (int*)
//         x        - input vector (float*)
//         y        - output vector (float*)
// bounds: none
// launch: grid-stride loop with shared memory for row pointers

extern "C" __global__ void kernel_entry(float* Arowptrs, float* Aval, int* Acolidx, float* x, float* y) {
    extern __shared__ float s_Arowptrs[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    // Load row pointers into shared memory
    s_Arowptrs[threadIdx.x] = Arowptrs[idx];
    __syncthreads();

    y[idx] = 0.0f;
    for (unsigned int i = s_Arowptrs[threadIdx.x]; i <= s_Arowptrs[threadIdx.x + 1]; ++i) { // Out-of-bounds write
        unsigned int colidx = Acolidx[i];
        if (colidx >= blockDim.x) break; // Bounds check
        y[idx] += Aval[i] * x[colidx];
    }
}
