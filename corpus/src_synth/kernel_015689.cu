// task: Compute 2D `float` horizontal heat diffusion using an implicit scheme (Jacobi).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: input/output 2D float array, dx: grid spacing in x direction, dy: grid spacing in y direction, dt: time step, n: number of rows, m: number of columns
// bounds: u must be at least (n+1) x (m+1) to allow for ghost cells on all sides
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m

extern "C" __global__ void kernel_entry(float* u, float dx, float dy, float dt, int n, int m) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < n - 1 && y >= 1 && y < m - 1) {
        const float u_n = u[(y + 1) * (m + 2) + x]; // unchanged
        const float u_s = u[(y - 1) * (m + 2) + x]; // unchanged
        const float u_e = u[y * (m + 2) + x + 1];   // unchanged
        const float u_w = u[y * (m + 2) + x];     // shifted by -1

        u[y * (m + 2) + x] = ((u_n + u_s + u_e + u_w) / 4.0f - dt / dx * (dx - dy) * u_n -
                               dt / dx * (dy - dx) * u_s - dt / dy * (dx - dy) * u_e - dt / dy * (dy - dx) * u_w +
                               dt * dx * dy * u[y * (m + 2) + x]) /
                             (1.0f + dt * (1.0f / dx / dx + 1.0f / dy / dy));
    }
}
