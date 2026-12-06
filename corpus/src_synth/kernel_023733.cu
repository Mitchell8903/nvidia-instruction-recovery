// task: 2D FDM with a flux limiter (e.g., minmod) for advection (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_in: input array, u_out: output array, dx: grid spacing in x direction, dy: grid spacing in y direction, dt: time step
// bounds: u_in and u_out are 2D arrays with bounds [1:Nx+1][1:Ny+1], dx > 0, dy > 0, dt > 0
// launch: 2D block configuration, grid size must be at least Nx x Ny

__device__ float minmod(float a, float b) {
    return (a < 0 && b < 0) ? max(a, b) : ((a > 0 && b > 0) ? min(a, b) : 0);
}

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, float dx, float dy, float dt, int Nx, int Ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < Nx - 1 && idy > 0 && idy < Ny - 1) {
        const int i = idx + 1;
        const int j = idy + 1;
        float u_cent = u_in[i * (Ny + 2) + j];

        float du_x_pos = u_in[(i + 1) * (Ny + 2) + j] - u_cent;
        float du_x_neg = u_cent - u_in[(i - 1) * (Ny + 2) + j];
        float du_y_pos = u_in[i * (Ny + 2) + (j + 1)] - u_cent;
        float du_y_neg = u_cent - u_in[i * (Ny + 2) + (j - 1)];

        float lim_x = minmod(du_x_pos, du_x_neg);
        float lim_y = minmod(du_y_pos, du_y_neg);

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        u_out[i * (Ny + 2) + j] = u_cent + dt * ((lim_x / dx) * du_x_pos - (lim_x / dx) * du_x_neg +
                                               (lim_y / dy) * du_y_pos - (lim_y / dy) * du_y_neg);
    }
}
