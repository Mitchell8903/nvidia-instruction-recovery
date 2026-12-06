// task: FDTD 3D ADI-FDTD Ex update (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float* d_E, const float* h_E, const float* h_dE, int nx, int ny, int nz, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    long long offset = idz * nx * ny + idy * nx + idx;

    d_E[offset] += dt * h_dE[offset]; // Change to out-of-bounds read
    d_E[offset] = clamp(d_E[offset], -1.0f, 1.0f);
}
