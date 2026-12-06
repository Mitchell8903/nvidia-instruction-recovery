// task: Calculate matrix-fracture transfer function (double, Warren-Root model)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a - double pointer to input matrix, n - size of matrix
// bounds: a is a square matrix with n rows and columns
// launch: 1 block, grid-stride loop, n must be power of 2
extern "C" __global__ void kernel_entry(double* a, int n) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    const double E = 210e9; // Young's modulus
    const double nu = 0.3;   // Poisson's ratio
    const double c = sqrt(E / (2 * (1 + nu))); // Wave speed

    for (long long col = row; col < n; ++col) {
        if (row == col) continue;
        const double d = a[row * n + col];
        if (d <= 0) continue;

        const double T = exp(-c * d); // Transfer function
        atomicAdd(&a[col * n + row], T); // OOB WRITE: change to &a[(col + 1) * n + row]
    }
}
