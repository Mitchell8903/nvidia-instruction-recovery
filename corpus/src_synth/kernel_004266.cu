// task: Graph spectral embedding: eigenvalue sorting (float eigenvalue)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix, n: size of matrix, eigenvalues: output array for eigenvalues
// bounds: A is a square matrix of size n x n, eigenvalues is an array of size n
// launch: 1 block with n threads

extern "C" __global__ void kernel_entry(float* A, int n, float* eigenvalues) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n) { // Change from < to <= to introduce OOB write
        // Simulate eigenvalue extraction (replace with actual computation)
        eigenvalues[idx] = static_cast<float>(idx);
    }
}
