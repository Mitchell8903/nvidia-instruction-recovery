// task: Update molecular orbital coefficients using Jacobi rotation (double precision).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input matrix, n - size of the matrix, c, s - cosine and sine of the rotation angle
// bounds: 0 <= i, j < n, 0 <= k < n-1
// launch: grid-stride loop over (i, j) with block size (n/32, n/32)

extern "C" __global__ void kernel_entry(double* a, int n, double c, double s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < n && i != j && i > j) {
        long long k = 0;
        for (; k < n - 1; ++k) {
            double a_ik = a[(k * n) + i];
            double a_jk = a[(k * n) + j];

            // Removed __syncthreads() to introduce WAR race
            a[(k * n) + i] = c * a_ik - s * a_jk;
            a[(k * n) + j] = c * a_jk + s * a_ik;
        }
    }
}
