// task: Compute pseudo-inverse of a small rectangular matrix using SVD components (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A, 
    float* U, 
    float* S, 
    float* Vt,
    int m, 
    int n) {

    // Bounds assumptions:
    // A is a valid matrix with dimensions m x n
    // U is a valid matrix for storing the left singular vectors with dimensions m x min(m,n)
    // S is a valid array for storing the singular values with dimensions min(m,n)
    // Vt is a valid matrix for storing the transpose of the right singular vectors with dimensions min(m,n) x n
    // launch contract: grid stride loop over the elements of A

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = idx / n;
    const int col = idx % n;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < m; ++k) {
            sum += A[row * n + k] * U[k * n + col];
        }
        Vt[col * m + row] = sum / S[row];
    }
}
