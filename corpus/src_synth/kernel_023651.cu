// task: 3D Explicit Leapfrog method for Wave equation (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u, double* u_new, double* u_old, double dx2, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < 1 || idx >= nx - 1 || idy < 1 || idy >= ny - 1 || idz < 1 || idz >= nz - 1) return;

    double laplacian = 
        u[(idx-1)*ny*nz + idy*nz + idz] +
        u[(idx+1)*ny*nz + idy*nz + idz] -
        2 * u[idx*ny*nz + idy*nz + idz] +
        u[idx*(ny-2)*nz + (idy-1)*nz + idz] +
        u[idx*(ny-2)*nz + (idy+1)*nz + idz] -
        2 * u[idx*(ny-2)*nz + idy*nz + idz] +
        u[idx*(ny-2)*(nz-2) + (idy-1)*(nz-2) + (idz-1)] +
        u[idx*(ny-2)*(nz-2) + (idy+1)*(nz-2) + (idz-1)] +
        u[idx*(ny-2)*(nz-2) + idy*nz + (idz-1)] -
        2 * u[idx*(ny-2)*(nz-2) + idy*nz + idz] +
        u[(idx-1)*(ny-2)*(nz-2) + (idy+1)*(nz-2) + (idz-1)] +
        u[(idx+1)*(ny-2)*(nz-2) + (idy-1)*(nz-2) + (idz-1)] -
        2 * u[idx*(ny-2)*(nz-2) + idy*nz + idz];

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    u_new[idx*ny*nz + idy*nz + idz] = 2 * u[idx*ny*nz + idy*nz + idz] - u_old[idx*ny*nz + idy*nz + idz] + dx2 * laplacian;
}
