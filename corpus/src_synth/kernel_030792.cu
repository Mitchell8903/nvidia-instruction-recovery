// task: FDTD 3D update for fluid-structure interaction (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dx - grid spacing in x direction
// bounds: grid indices i, j, k range from 0 to N-1 where N is grid size
// launch: gridDim.x = gridDim.y = gridDim.z = (N + blockDim.x - 1) / blockDim.x

__device__ float laplacian(float* u, int i, int j, int k, int N) {
    float lap = -6.0f * u[i * N * N + j * N + k];
    if (i > 0) lap += u[(i-1) * N * N + j * N + k];
    if (i < N-1) lap += u[(i+1) * N * N + j * N + k];
    if (j > 0) lap += u[i * N * N + (j-1) * N + k];
    if (j < N-1) lap += u[i * N * N + (j+1) * N + k];
    if (k > 0) lap += u[i * N * N + j * N + (k-1)];
    if (k < N-1) lap += u[i * N * N + j * N + (k+1)];
    return lap;
}

extern "C" __global__ void kernel_entry(float* u, float dx, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float lap = laplacian(u, i, threadIdx.y, threadIdx.z, N);
    u[i * N * N + threadIdx.y * N + threadIdx.z] += lap * dx * dx / 6.0f;
}
