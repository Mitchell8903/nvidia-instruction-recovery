// task: Fused kernel: Compute pressure and viscosity forces (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p_in: input pressure field, v_in: input velocity field, p_out: output pressure field, v_out: output velocity field
// bounds: p_in, v_in, p_out, v_out are 3D arrays with dimensions [nx][ny][nz]
// launch: <launch contract>
extern "C" __global__ void kernel_entry(float* p_in, float* v_in, float* p_out, float* v_out, int nx, int ny, int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    // Compute pressure force
    float pressure_force_x = 0.0f, pressure_force_y = 0.0f, pressure_force_z = 0.0f;
    if (idx > 0 && idx < nx - 1) pressure_force_x += p_in[(idz * ny + idy) * nx + idx + 1] - p_in[(idz * ny + idy) * nx + idx];
    if (idy > 0 && idy < ny - 1) pressure_force_y += p_in[(idz * ny + idy + 1) * nx + idx] - p_in[(idz * ny + idy) * nx + idx];
    if (idz > 0 && idz < nz - 1) pressure_force_z += p_in[((idz + 1) * ny + idy) * nx + idx] - p_in[(idz * ny + idy) * nx + idx];

    // Compute viscosity force
    float viscosity_force_x = 0.0f, viscosity_force_y = 0.0f, viscosity_force_z = 0.0f;
    if (idx > 0 && idx < nx - 1) viscosity_force_x += v_in[(idz * ny + idy) * nx + idx + 1] - v_in[(idz * ny + idy) * nx + idx];
    if (idy > 0 && idy < ny - 1) viscosity_force_y += v_in[(idz * ny + idy + 1) * nx + idx] - v_in[(idz * ny + idy) * nx + idx];
    if (idz > 0 && idz < nz - 1) viscosity_force_z += v_in[((idz + 1) * ny + idy) * nx + idx] - v_in[(idz * ny + idy) * nx + idx];

    // Apply forces to output arrays
    p_out[(idz * ny + idy) * nx + idx] = pressure_force_x; // Race condition here due to missing __syncthreads()
    v_out[(idz * ny + idy) * nx + idx] = viscosity_force_y;
}
