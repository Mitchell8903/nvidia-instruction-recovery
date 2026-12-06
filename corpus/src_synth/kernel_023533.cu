// task: 3D ADI solver X-sweep (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u - input/output array of size n x m x k, dt - time step, dx - spatial step
// bounds: u[0:n, 0:m, 0:k] is valid
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m, gridDim.z * blockDim.z >= k

__device__ float adi_x_sweep(const float* __restrict__ u, float* __restrict__ u_new, int n, int m, int k, float dt, float dx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int j = 0; j < m; ++j) {
            for (int l = 0; l < k; ++l) {
                int base = idx * m * k + j * k + l;
                u_new[base] = u[base] - dt / dx * (u[base + 1] - 2 * u[base] + u[base - 1]);
            }
        }
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* __restrict__ u, float* __restrict__ u_new, int n, int m, int k, float dt, float dx) {
    adi_x_sweep(u, u_new, n, m, k, dt, dx);
}
