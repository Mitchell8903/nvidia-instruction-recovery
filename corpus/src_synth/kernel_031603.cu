// task: WLS normal equations solver (G * dx = H^T * W * dz, double, Cholesky)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* G, double* dx, double* H, double* dz, double* W, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int i = 0; i < m; ++i) {
        sum += H[i * n + idx] * dz[i];
    }

    // Removed __syncthreads()

    dx[idx] = 0.0;
    for (int i = 0; i < n; ++i) {
        dx[idx] += G[i * n + idx] * sum;
    }

    dx[idx] *= W[idx];
}
