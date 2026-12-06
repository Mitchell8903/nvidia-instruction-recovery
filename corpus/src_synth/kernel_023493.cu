// task: 2D Jacobi iteration for Laplace equation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u[0..n-1][0..m-1]: input/output array
// bounds: n > 0, m > 0
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m
extern "C" __global__ void kernel_entry(float* d_u) {
    const int n = gridDim.x * blockDim.x;
    const int m = gridDim.y * blockDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < n - 1 && y > 0 && y < m - 1) {
        float u_new = (
            d_u[(y - 1) * n + x] +
            d_u[y * n + x - 1] +
            d_u[y * n + x + 1] +
            d_u[(y + 1) * n + x]
        ) / 4.0f;

        d_u[y * n + x] = u_new; // Removed __syncthreads()
    }
}
