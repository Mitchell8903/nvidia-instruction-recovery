// task: Compute the divergence of a 3D vector field (float, central difference stencil)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: input 3D vector field (float), d_u_x: output divergence in x direction (float pointer), d_u_y: output divergence in y direction (float pointer), d_u_z: output divergence in z direction (float pointer)
// bounds: u is a valid 3D array with dimensions [nx, ny, nz]
// launch: kernel must be launched with grid size (1, 1, 1) and block size (nx, ny, nz)

extern "C" __global__ void kernel_entry(const float* const __restrict__ u,
                                        float* const __restrict__ d_u_x,
                                        float* const __restrict__ d_u_y,
                                        float* const __restrict__ d_u_z,
                                        int nx, int ny, int nz) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= 1 && ix < nx - 1 && iy >= 1 && iy < ny - 1 && iz >= 1 && iz < nz - 1) {
        const int idx = iz * nx * ny + iy * nx + ix;
        d_u_x[idx] = u[idx + nx * ny]; // WAW race here: multiple threads write to d_u_x[idx]
        d_u_y[idx] = u[idx + nx];
        d_u_z[idx] = u[idx + 1];
    }
}
