// task: 2D Elastic FDM 9-point S-wave update, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* w, float* dudt, float* dvdt, float* dwdt, float dt, const int nx, const int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 1 || idx >= nx - 1 || idy < 1 || idy >= ny - 1) return; // Boundary conditions

    const float h = dt * 0.5f; // Half time step
    const int i = idx - 1;
    const int j = idy - 1;
    const int ij = i + nx * j;

    const float u_xx = (u[ij] + u[(i+2)*nx + j] - 2.0f * u[(i+1)*nx + j]) / h / h;
    const float u_yy = (u[ij] + u[ij + nx] - 2.0f * u[(i+1)*nx + idy]) / h / h;

    const float v_xx = (v[ij] + v[(i+2)*nx + j] - 2.0f * v[(i+1)*nx + j]) / h / h;
    const float v_yy = (v[ij] + v[ij + nx] - 2.0f * v[(i+1)*nx + idy]) / h / h;

    const float w_xx = (w[ij] + w[(i+2)*nx + j] - 2.0f * w[(i+1)*nx + j]) / h / h;
    const float w_yy = (w[ij] + w[ij + nx] - 2.0f * w[(i+1)*nx + idy]) / h / h;

    dudt[ij] = u_xx + u_yy; // Out-of-bounds write here
    dvdt[ij] = v_xx + v_yy;
    dwdt[ij] = w_xx + w_yy;
}
