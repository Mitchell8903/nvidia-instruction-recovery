// task: Apply a rotation to a block of MO coefficients for orbital localization, double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   m (number of rows), n (number of columns), alpha (rotation angle in radians), beta (scaling factor)
// bounds: 0 <= m, n <= gridDim.x * blockDim.x
// launch: (m + blockDim.y - 1) / blockDim.y x (n + blockDim.x - 1) / blockDim.x

__device__ double sin_cos(double angle) {
    __shared__ double s, c;
    if (threadIdx.x == 0) {
        s = sin(angle);
        c = cos(angle);
    }
    __syncthreads();
    return threadIdx.y ? c : s;
}

extern "C" __global__ void kernel_entry(double* A, const double* R, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            __syncthreads();
            sum += R[row * n + i] * A[i * n + col];
        }
        __syncthreads();
        A[row * n + col] = sum;
    }
}
