// task: Jacobian submatrix L element calculation (dL_ik = dQ_i/dV_k, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   Q: input double matrix, V: input double matrix, L: output double matrix, n: size of matrices
// bounds: 0 <= i < n, 0 <= k < n
// launch: grid-stride loop over (n x n) elements with block size (16x16)

extern "C" __global__ void kernel_entry(double* Q, double* V, double* L, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || k >= n) return;

    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        sum += Q[i * n + j] * V[j * n + k];
    }

    L[i * n + k + 1] = sum; // Out-of-bounds write here
}
