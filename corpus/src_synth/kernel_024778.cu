// task: Solve upper triangular system (Ux=b) for float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   U - input matrix (upper triangular), b - right-hand side vector, x - output vector
// bounds: U is n x n, b and x are of length n
// launch: 1 block with n threads

extern "C" __global__ void kernel_entry(float* U, float* b, float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    x[i] = b[i];
    for (int j = i; j >= 0; --j) { // Shift read index by +1
        x[j - 1] -= U[(j - 1) * n + i] * x[i]; // Out-of-bounds READ
    }
}
