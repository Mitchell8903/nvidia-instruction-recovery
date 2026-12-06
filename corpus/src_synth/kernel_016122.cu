// task: Compute 3D turbulent kinetic energy from velocity fluctuations (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: double* input velocity field, v: double* input velocity field, w: double* input velocity field, tke: double* output turbulence kinetic energy field
// bounds: u, v, w, and tke arrays are of size nx * ny * nz. Each dimension is at least 3.
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ double compute_squared_difference(double a, double b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const double* u, const double* v, const double* w, double* tke, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        double u_i = u[z * nx * ny + y * nx + x];
        double v_i = v[z * nx * ny + y * nx + x];
        double w_i = w[z * nx * ny + y * nx + x];

        tke[z * nx * ny + y * nx + x] = compute_squared_difference(u_i, u_i - (x > 0 ? u[z * nx * ny + y * nx + (x - 1)] : 0.0))
                                      + compute_squared_difference(v_i, v_i - (y > 0 ? v[z * nx * ny + (y - 1) * nx + x] : 0.0))
                                      + compute_squared_difference(w_i, w_i - (z > 0 ? w[(z - 1) * nx * ny + y * nx + x] : 0.0));
    }
}
