// task: 2D FDM for Reaction-Diffusion system (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_size_x: width of the grid in cells
// bounds: grid_size_x > 0, grid_size_y > 0
// launch: (grid_size_x + 255) / 256, (grid_size_y + 255) / 256

extern "C" __global__ void kernel_entry(float* u, float* v, const int grid_size_x, const int grid_size_y, const float dt, const float diffusion_u, const float diffusion_v, const float f, const float k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < grid_size_x && y < grid_size_y) {
        __shared__ float u_sh[3][3];
        __shared__ float v_sh[3][3];

        // Load data into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int idx_x = x + i;
                int idx_y = y + j;
                u_sh[i + 1][j + 1] = (idx_x >= 0 && idx_x < grid_size_x && idx_y >= 0 && idx_y < grid_size_y) ? u[idx_y * grid_size_x + idx_x] : 0.0f;
                v_sh[i + 1][j + 1] = (idx_x >= 0 && idx_x < grid_size_x && idx_y >= 0 && idx_y < grid_size_y) ? v[idx_y * grid_size_x + idx_x] : 0.0f;
            }
        }

        __syncthreads();

        // Compute Laplacian
        float lap_u = u_sh[1][0] - 2 * u_sh[1][1] + u_sh[1][2] +
                      u_sh[0][1] - 2 * u_sh[1][1] + u_sh[2][1];
        float lap_v = u_sh[1][0] - 2 * u_sh[1][1] + u_sh[1][2] +
                      u_sh[0][1] - 2 * u_sh[1][1] + u_sh[2][1];

        // Reaction-Diffusion update
        float new_u = u[x * grid_size_y + y] + diffusion_u * lap_u - f * u[x * grid_size_y + y] * v[x * grid_size_y + y];
        float new_v = v[x * grid_size_y + y] + diffusion_v * lap_v + f * u[x * grid_size_y + y] * v[x * grid_size_y + y] - k * v[x * grid_size_y + y];

        // Store the results
        u[x * grid_size_y + y] = new_u;
        v[x * grid_size_y + y] = new_v;  // Injected oob_write here: remove bounds check
    }
}
