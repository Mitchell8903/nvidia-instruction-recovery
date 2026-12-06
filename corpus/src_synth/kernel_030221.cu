// task: FDTD 2D TEz Hy update (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Ex: float pointer to electric field x component
// bounds: Ex[0:nx][0:ny], Hx[0:nx][0:ny], By[0:nx][0:ny]
// launch: gridDim.x*blockDim.x >= nx, gridDim.y*blockDim.y >= ny

extern "C" __global__ void kernel_entry(float *Ex, float *Hx, float *By, int nx, int ny) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    __shared__ float s_Hx[32][32];
    __shared__ float s_By[32][32];

    // Load Hx and By into shared memory
    s_Hx[threadIdx.y][threadIdx.x] = Hx[iy * nx + ix];
    s_By[threadIdx.y][threadIdx.x] = By[iy * nx + ix];

    __syncthreads();

    if (ix < nx - 1) { // Change the condition to introduce barrier divergence
        Ex[iy * nx + ix] += s_Hx[threadIdx.y][threadIdx.x + 1] - s_Hx[threadIdx.y][threadIdx.x];
    }

    __syncthreads();
}
