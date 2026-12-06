// task: Solve 2x2 linear system (Av=b) for flow (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - 4x2 matrix (in row-major order), b - 2 vector, x - output 2 vector
// bounds: None
// launch: Grid size (1, 1) and block size (1, 1)

extern "C" __global__ void kernel_entry(double* A, double* b, double* x) {
    const int i = threadIdx.x;

    if (i >= 2) return; // Bounds check for vector indices

    // Shared memory to store matrix row
    __shared__ double sA[4];
    sA[i * 2] = A[i * 2];
    sA[i * 2 + 1] = A[i * 2 + 1];
    __syncthreads();

    // Gaussian elimination to solve for x
    if (i == 0) {
        double m = sA[3] / sA[2];
        sA[3] -= m * sA[1];
        b[1] -= m * b[0]; // Removed __syncthreads() here
    }

    // Back substitution to find x
    if (i == 1) {
        x[1] = sA[3] / sA[2];
        x[0] = (b[0] - sA[1] * x[1]) / sA[0];
    }
}
