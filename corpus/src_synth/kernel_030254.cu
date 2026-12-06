// task: FDTD 3D Hx update for 8-bit material indices (int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   Ei: input electric field data (float), size [nx*ny*nz]
//         Eo: output electric field data (float), size [nx*ny*nz]
//         Hx: magnetic field update in x-direction (float), size [nx-1]*[ny]*[nz]
//         Hy: magnetic field update in y-direction (float), size [nx]*[ny-1]*[nz]
//         Hz: magnetic field update in z-direction (float), size [nx]*[ny]*[nz-1]
//         dt: time step size (float)
// bounds: nx, ny, nz are positive integers
// launch: 1D grid of size ((nx+7)/8)*((ny+31)/32)*((nz+31)/32), block of size 8x32x32

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(
    const float* Ei,
    float* Eo,
    const float* Hx,
    const float* Hy,
    const float* Hz,
    int nx,
    int ny,
    int nz,
    float dt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx - 1 || idy >= ny - 1 || idz >= nz) {
        return;
    }

    long long idx3d = (long long)idz * nx * ny + (long long)idy * nx + idx;
    float hx_val = Hx[idx3d];
    // Removed __syncthreads() here to introduce WAR data race
    float hy_val = Hy[idz * nx * (ny - 1) + idy * nx + idx];
    float hz_val = Hz[idz * nx * ny + idy * nx + idx];

    Eo[idx3d] = clamp(Ei[idx3d] - dt * (hx_val + hy_val + hz_val), -1.0f, 1.0f);
}
