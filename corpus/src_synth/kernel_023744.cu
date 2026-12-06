// task: 3D FDM for level set method advection (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dt - double, time step
// bounds: grid size (nx, ny, nz) is a power of 2
// launch: gridDim.x = blockDim.x * ((nx + blockDim.x - 1) / blockDim.x),
//         gridDim.y = blockDim.y * ((ny + blockDim.y - 1) / blockDim.y),
//         gridDim.z = blockDim.z * ((nz + blockDim.z - 1) / blockDim.z)
extern "C" __global__ void kernel_entry(double dt, double* phi, double* phi_old, int nx, int ny, int nz) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    double phi_center = phi_old[ix + iy * nx + iz * nx * ny];
    double phi_nx = ix > 0 ? phi_old[(ix - 1) + iy * nx + iz * nx * ny] : phi_center;
    double phi_px = ix < nx - 1 ? phi_old[(ix + 1) + iy * nx + iz * nx * ny] : phi_center;
    double phi_ny = iy > 0 ? phi_old[ix + (iy - 1) * nx + iz * nx * ny] : phi_center;
    double phi_py = iy < ny - 1 ? phi_old[ix + (iy + 1) * nx + iz * nx * ny] : phi_center;
    double phi_nz = iz > 0 ? phi_old[ix + iy * nx + (iz - 1) * nx * ny] : phi_center;
    double phi_pz = iz < nz - 1 ? phi_old[ix + iy * nx + (iz + 1) * nx * ny] : phi_center;

    double div = (phi_px - phi_nx + phi_py - phi_ny + phi_pz - phi_nz) / (double)(nx * ny * nz);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    phi[ix + iy * nx + iz * nx * ny] = phi_center - dt * div;
}
