// task: FDTD 3D Hx update (half precision)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Hx, float* Ey, float* Ez, int nx, int ny, int nz, float dt) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    int index = ix + iy * nx + iz * nx * ny;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    Hx[index] += dt * (Ey[index + 1] - Ey[index]) / nx;
}
