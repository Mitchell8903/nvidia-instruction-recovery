// task: FDTD 2D pressure update with a time-varying source (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_new - output grid for updated pressures (float*), 
//         p_old - input grid of previous pressures (const float*),
//         f     - time-varying force field (const float*),
//         nx    - number of grid points in x-direction (int),
//         ny    - number of grid points in y-direction (int),
//         dt    - time step size (float)
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: grid stride loop over (nx, ny), block size configurable

__device__ float boundary_condition(float value) {
    return value;
}

extern "C" __global__ void kernel_entry(float* p_new, const float* p_old, const float* f, int nx, int ny, float dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny) return;

    __shared__ float p_old_sh[16][16];
    __shared__ float f_sh[16][16];

    int ix = threadIdx.x, iy = threadIdx.y;
    p_old_sh[ix][iy] = boundary_condition(p_old[i + nx * j]);
    f_sh[ix][iy] = f[i + nx * j];

    __syncthreads();

    float dx2 = 0.5f * dt * (p_old_sh[(ix+1)%16][iy] - p_old_sh[(ix-1+16)%16][iy]);
    float dy2 = 0.5f * dt * (p_old_sh[ix][(iy+1)%16] - p_old_sh[ix][(iy-1+16)%16]);

    float pressure_update = dx2 + dy2 + dt * f_sh[ix][iy];

    p_new[i + nx * j] = boundary_condition(pressure_update);
}
