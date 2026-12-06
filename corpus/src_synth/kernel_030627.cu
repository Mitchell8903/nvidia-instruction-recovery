// task: FDTD 3D velocity update with heterogeneous media (float)
// injection_type: safe

// args:   float *vel, float *rho, float *eps, float dt, int nx, int ny, int nz
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx+16)/16, (ny+16)/16, (nz+16)/16

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float *vel, float *rho, float *eps, float dt, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny * nz) {
        int x = idx % nx;
        int y = (idx / nx) % ny;
        int z = idx / (nx * ny);

        float divEz, divEy, divEx;
        divEz = divEy = divEx = 0.0f;

        if (x > 0 && x < nx - 1) {
            divEx += (vel[idx + nx * ny] - vel[idx]) / dt;
        }
        if (y > 0 && y < ny - 1) {
            divEy += (vel[idx + nx] - vel[idx]) / dt;
        }
        if (z > 0 && z < nz - 1) {
            divEz += (vel[idx + 1] - vel[idx]) / dt;
        }

        float accel = -dt * eps[idx] / rho[idx] * (divEx + divEy + divEz);
        vel[idx] += clamp(accel, -1.0f, 1.0f);

        __syncthreads();
    }
}
