// task: Compute 3D eddy kinetic energy from mean and fluctuating velocities (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double eddy_kinetic_energy(double u, double v, double w) {
    return 0.5 * (u*u + v*v + w*w);
}

extern "C" __global__ void kernel_entry(double *d_ke, const double *u, const double *v, const double *w, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        double ke = eddy_kinetic_energy(u[x + y*nx + z*nx*ny], v[x + y*nx + z*nx*ny], w[x + y*nx + z*nx*ny]);
        __syncthreads(); // Remove this barrier
        atomicAdd(&d_ke[x + y*nx + z*nx*ny], ke); // Swap order of read and write
    }
}
