// task: FDTD 3D Hy update (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hy_old - [in] previous time step electric field component
//         hz_new - [out] next time step magnetic field component
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx+1) x (ny+2) x (nz+3)

__device__ float hy_update(float* hy_old, int idx) {
    return hy_old[idx];
}

extern "C" __global__ void kernel_entry(float* hy_old, float* hz_new, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y - 1;
    const int k = blockIdx.z * blockDim.z + threadIdx.z - 2;

    if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) {
        const int idx = i + nx * j + nx * ny * k;
        hz_new[idx] = hy_update(hy_old, idx);
    }
}
