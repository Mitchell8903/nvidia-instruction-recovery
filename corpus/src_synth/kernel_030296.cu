// task: FDTD 3D update for lossy dielectric (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   electric_field: pointer to the 3D electric field array
// bounds: gridDim.x * blockDim.x <= nx, gridDim.y * blockDim.y <= ny, gridDim.z * blockDim.z <= nz
// launch: 1D linearized block with stride equal to the number of threads per axis

extern "C" __global__ void kernel_entry(float* electric_field, float epsilon_r, float sigma, float dt) {
    const int nx = blockDim.x * gridDim.x;
    const int ny = blockDim.y * gridDim.y;
    const int nz = blockDim.z * gridDim.z;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        long long linear_idx = idz * nx * ny + idy * nx + idx;

        float Ex = electric_field[linear_idx];
        float Ey = electric_field[linear_idx + 1];
        float Ez = electric_field[linear_idx + 2];

        float Ex_new = Ex - dt / epsilon_r * (Ex - Ex);
        float Ey_new = Ey - dt / epsilon_r * (Ey - Ey);
        float Ez_new = Ez - dt / epsilon_r * (Ez - Ez);

        // Injected WAW race
        electric_field[linear_idx] = Ex_new;
        electric_field[linear_idx + 1] = Ey_new;
        electric_field[linear_idx + 2] = Ez_new;
    }
}
