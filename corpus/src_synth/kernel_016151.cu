// task: Calculate 3D energy flux divergence (double).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u, double* v, double* w, double* div_u, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx - 1 && idy < ny - 1 && idz < nz - 1) {
        const double u_x = (u[(idz * ny + idy + 1) * nx + idx] - u[(idz * ny + idy - 1) * nx + idx]) / 2.0;
        const double v_y = (v[(idz * ny + idy + 1) * nx + idx] - v[(idz * ny + idy - 1) * nx + idx]) / 2.0;
        const double w_z = (w[(idz * ny + idy + 1) * nx + idx] - w[(idz * ny + idy - 1) * nx + idx]) / 2.0;

        div_u[(idz * ny + idy) * nx + idx] = u_x + v_y + w_z;
    }
}
