// task: Jacobi rotation on a small 2x2 matrix (double precision).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A[4]: Input matrix elements in row-major order (a00, a01, a10, a11)
// bounds: A must be at least 2x2
// launch: gridDim.x * blockDim.x >= 4, blockDim.x = 2

extern "C" __global__ void kernel_entry(double* A) {
    // Shared memory for matrix elements
    __shared__ double sA[4];

    // Load matrix elements into shared memory
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 4) {
        sA[idx] = A[idx];
    }
    __syncthreads();

    // Perform Jacobi rotation on the sub-matrix in shared memory
    if (idx == 0) {
        double a00 = sA[0];
        double a01 = sA[1];
        double a10 = sA[2];
        double a11 = sA[3];

        // Jacobi rotation matrix elements
        double c = (a00 + a11) / sqrt((a00 - a11) * (a00 - a11) + 4 * a01 * a10);
        double s = (a00 - a11) * c + 2 * a01 * a10;
        s /= (s * s + a01 * a10);

        // Update elements
        sA[0] = c * c * a00 + 2 * c * s * a01 - s * s * a11;
        sA[1] = c * s * a00 + (c * c - s * s) * a01 + s * s * a10;
        sA[2] = s * s * a00 - 2 * c * s * a01 + c * c * a11;
        sA[3] = -s * s * a00 + (c * c - s * s) * a01 + c * s * a10;

        // Write updated elements back to global memory
        A[0] = sA[0];
        A[1] = sA[1];
        A[2] = sA[2];
        A[3] = sA[3];
    }
}
