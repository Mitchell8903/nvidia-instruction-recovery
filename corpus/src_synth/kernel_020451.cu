// task: Evaluate density matrix P elements with different spins (alpha/beta) for unrestricted HF, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   P: output density matrix, n: number of orbitals, alpha: alpha spin orbital data, beta: beta spin orbital data
// bounds: 0 <= i, j < n, alpha and beta point to valid arrays of size n*n
// launch: gridDim.x * blockDim.x >= n, blockDim.x is power of 2

extern "C" __global__ void kernel_entry(float* P, int n, const float* alpha, const float* beta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Change to i <= n
        for (int j = 0; j < n; ++j) {
            P[i * n + j] = alpha[i * n + j] * alpha[j * n + i] + beta[i * n + j] * beta[j * n + i];
        }
    }
}
