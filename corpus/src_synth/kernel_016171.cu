// task: Compute 3D geostrophic wind components from geopotential height (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_geopotential: input geopotential heights, double pointer
// bounds: d_geopotential is a 2D array with dimensions nx x ny
// launch: minimum grid size (1, 1), block size (16, 1)
extern "C" __global__ void kernel_entry(double* d_geopotential, int nx, int ny) {
    // Calculate global indices
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for 2D array access
    if (idx >= nx || idy >= ny) return;

    // Temporary storage for geopotential values
    double g_up = 0, g_down = 0, g_left = 0, g_right = 0;

    // Compute differences in geopotential for wind components
    if (idy > 0) g_up = d_geopotential[idy * nx + idx];
    if (idy < ny - 1) g_down = d_geopotential[(idy + 1) * nx + idx];
    if (idx > 0) g_left = d_geopotential[idy * nx + idx - 1];
    if (idx < nx - 1) g_right = d_geopotential[idy * nx + idx + 1];

    // Compute geostrophic wind components
    double u_wind = (g_up - g_down) / 2.0;
    double v_wind = (g_left - g_right) / 2.0;

    // Store results in shared memory
    __shared__ double s_u[16][17];
    __shared__ double s_v[17][16];

    s_u[threadIdx.y][threadIdx.x] = u_wind;
    s_v[threadIdx.y][threadIdx.x + 1] = v_wind;

    // Write back to global memory if within bounds
    if (idx < nx && idy < ny) {
        d_geopotential[idy * nx + idx] = s_u[threadIdx.y][threadIdx.x];
        d_geopotential[(idy * nx + idx) + 1] = s_v[threadIdx.y][threadIdx.x + 1];
    }
}
