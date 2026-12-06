// task: FDTD 3D Hx update for lumped element loading (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   Hx[3*nz*ny*nx] - 3D array of Hx field, float
// bounds: nz >= 2, ny >= 2, nx >= 2
// launch: (nz-1)*(ny-1)*(nx-1), (1,1,1)

__device__ float calc_lumped_element(float *Hx, int nz, int ny, int nx, int iz, int iy, int ix) {
    float hx = Hx[(iz+1)*nx*ny + iy*nx + ix];
    float hy = Hx[iz*nx*ny + (iy+1)*nx + ix];
    float hz = Hx[iz*nx*ny + iy*nx + (ix+1)];
    return (hx - hy) / nx + (hy - hz) / ny + (hz - hx) / nz;
}

extern "C" __global__ void kernel_entry(float *Hx, int nz, int ny, int nx) {
    int iz = blockIdx.z * blockDim.z + threadIdx.z + 1;
    int iy = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int ix = blockIdx.x * blockDim.x + threadIdx.x + 1;

    if (iz >= nz - 1 || iy >= ny - 1 || ix >= nx - 1) {
        return;
    }

    float lumped_element = calc_lumped_element(Hx, nz, ny, nx, iz, iy, ix);
    Hx[iz*nx*ny + iy*nx + ix] += lumped_element;

    __syncthreads();
}
