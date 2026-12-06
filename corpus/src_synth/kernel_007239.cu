// task: Compute convective heat flux (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: velocity field, v: temperature field
// bounds: u and v have dimensions [nx][ny]
// launch: gridDim.x * blockDim.x == nx, gridDim.y * blockDim.y == ny

__device__ float interpolate(float* u, float* v, int i, int j) {
    return u[i * blockDim.y + j] * v[i * blockDim.y + j];
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* q, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    // Compute convective heat flux
    __syncthreads();  // Removed
    float qij = interpolate(u, v, idx, idy);
    q[idy * nx + idx] = qij;
}
