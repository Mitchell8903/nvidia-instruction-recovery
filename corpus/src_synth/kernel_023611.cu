// task: 3D FDM for Advection-Diffusion equation with upwinding (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u_in - input array of concentration, dudt_out - output array of concentration gradient
// bounds: grid size x, y, z >= 1
// launch: gridDim.x * blockDim.x = x, gridDim.y * blockDim.y = y, gridDim.z * blockDim.z = z

__device__ float upwind(float u, float upwind_u) {
    return (u > upwind_u) ? u : upwind_u;
}

extern "C" __global__ void kernel_entry(float* u_in, float* dudt_out, int x_size, int y_size, int z_size, float diffusion_coefficient, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= x_size || idy >= y_size || idz >= z_size) {
        return;
    }

    long long i_x = idx - 1;
    long long j_y = idy - 1;
    long long k_z = idz - 1;

    if (i_x < 0) i_x = 0; // Boundary condition: zero flux
    if (j_y < 0) j_y = 0; // Boundary condition: zero flux
    if (k_z < 0) k_z = 0; // Boundary condition: zero flux

    long long idx_center = idz * y_size * x_size + idy * x_size + idx;
    long long idx_left   = idz * y_size * x_size + idy * x_size + i_x;
    long long idx_up     = idz * y_size * x_size + j_y * x_size + idx;
    long long idx_back   = (k_z - 1) * y_size * x_size + idy * x_size + idx;

    float u_center = u_in[idx_center];
    float u_left   = u_in[idx_left];
    float u_up     = u_in[idx_up];
    float u_back   = u_in[idx_back];

    // Missing __syncthreads() here

    float dudt_value = diffusion_coefficient * (
        (u_center - u_left) / (idx_center - idx_left) +
        (u_center - u_up) / (idx_center - idx_up) +
        (u_center - u_back) / (idx_center - idx_back)
    );

    dudt_out[idx_center] = dudt_value * dt;
}
