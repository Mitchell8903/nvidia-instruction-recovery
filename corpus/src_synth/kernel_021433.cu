// task: Update float positions based on alpha, beta, delta (X1=X_alpha-A1*D_alpha, etc.)
// injection_type: safe

#include <cuda_runtime.h>

// args:   alpha[3] - float values for X, Y, Z components of alpha
//         beta[3]  - float values for X, Y, Z components of beta
//         delta[3] - float values for X, Y, Z components of delta
//         A[3]     - float values for X, Y, Z components of A
//         D[3]     - float values for X, Y, Z components of D
// bounds: 0 <= x < gridDim.x * blockDim.x for each dimension
// launch: Launch with a grid size of (1,1,1) and block size of (blockDim.x,blockDim.y,blockDim.z)
extern "C" __global__ void kernel_entry(float* X, const float* alpha, const float* beta, const float* delta, const float* A, const float* D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        X[idx] = alpha[idx] - A[idx] * delta[idx];
    }
}
