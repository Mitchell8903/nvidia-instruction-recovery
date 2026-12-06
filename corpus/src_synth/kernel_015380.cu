// task: Advance `double` electromagnetic fields using staggered grid and `__dmul_rn`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt - time step
// bounds: Ex, Ey, Ez are staggered grids with dimensions (nx+1, ny+1, nz)
// launch: gridDim.x * blockDim.x = nx + 2, gridDim.y * blockDim.y = ny + 2, gridDim.z * blockDim.z = nz + 2

extern "C" __global__ void kernel_entry(double dt, double* Ex, double* Ey, double* Ez) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y - 1;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (ix < 0 || ix >= gridDim.x * blockDim.x - 2 ||
        iy < 0 || iy >= gridDim.y * blockDim.y - 2 ||
        iz < 0 || iz >= gridDim.z * blockDim.z - 2) {
        return;
    }

    __syncthreads();

    double Ex_new = __dmul_rn(Ex[ix + (iy + 1) * (gridDim.x * blockDim.x) + iz], dt);
    double Ey_new = __dmul_rn(Ey[ix + iy * (gridDim.x * blockDim.x) + iz], dt);
    double Ez_new = __dmul_rn(Ez[ix + iy * (gridDim.x * blockDim.x) + iz], dt);

    Ex[ix + (iy + 1) * (gridDim.x * blockDim.x) + iz] = Ex_new;
    Ey[ix + iy * (gridDim.x * blockDim.x) + iz] = Ey_new;
    Ez[ix + iy * (gridDim.x * blockDim.x) + iz] = Ez_new;

    __syncthreads();
}
