// task: Calculate 2D Ertel potential vorticity on isentropic surfaces (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: u-component velocity (double)
//         v: v-component velocity (double)
//         ps: surface pressure (double)
//         dpdx: pressure gradient in x-direction (double)
//         dpdy: pressure gradient in y-direction (double)
// bounds: u, v, ps, dpdx, dpdy are 2D arrays with dimensions [ny][nx]
// launch: gridDim.x * blockDim.x >= nx and gridDim.y * blockDim.y >= ny

__device__ double calculate_ertel_potential_vorticity(double u, double v, double ps, double dpdx, double dpdy) {
    return (u * dpdy - v * dpdx) / ps;
}

extern "C" __global__ void kernel_entry(double* u, double* v, double* ps, double* dpdx, double* dpdy, double* output, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    long long linear_idx = idy * nx + idx;

    double u_val = u[linear_idx];
    double v_val = v[linear_idx];
    double ps_val = ps[linear_idx];
    double dpdx_val = dpdx[linear_idx];
    double dpdy_val = dpdy[linear_idx];

    output[linear_idx] = calculate_ertel_potential_vorticity(u_val, v_val, ps_val, dpdx_val, dpdy_val);
}
