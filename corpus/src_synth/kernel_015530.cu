// task: Calculate `double` oceanic vertical velocity from continuity equation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: double* - horizontal velocity field, v: double* - vertical velocity field, w: double* - output vertical velocity field
// bounds: grid dimensions (nx, ny, nz) are positive and constant; boundary conditions applied at the edges
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz

__device__ double continuity_equation(double u, double v, double w, double dx, double dy, double dz) {
    return (u / dx + v / dy + w / dz);
}

extern "C" __global__ void kernel_entry(
    double* u,
    double* v,
    double* w,
    double* output,
    int nx,
    int ny,
    int nz,
    double dx,
    double dy,
    double dz
) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z <= nz) { // Injected out-of-bounds write vulnerability
        double u_val = u[z * nx * ny + y * nx + x];
        double v_val = v[z * nx * ny + y * nx + x];
        output[z * nx * ny + y * nx + x] = continuity_equation(u_val, v_val, 0.0, dx, dy, dz);
    }
}
