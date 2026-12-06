// task: FDTD 3D Hy update with shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_hy: output array of float, h: input array of float, i: index in x dimension, j: index in y dimension, k: index in z dimension, nx: size of x dimension, ny: size of y dimension, nz: size of z dimension
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx+7)/8 * (ny+7)/8 * (nz+7)/8, (8, 8, 1)

__device__ float calculate_hy(float h_prev, float h_next, float dt) {
    return h_next + dt * (h_next - h_prev);
}

extern "C" __global__ void kernel_entry(float* d_hy, const float* h, int nx, int ny, int nz, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    __shared__ float s_hy[8][8][8];
    __syncthreads();

    int xi = i - 1, yi = j, zi = k;
    int xj = i + 1, yj = j, zj = k;
    if (xi >= 0 && xi < nx) s_hy[0][yi % 8][zi % 8] = h[xi * ny * nz + yi * nz + zi];
    else s_hy[0][yi % 8][zi % 8] = 0.0f;
    if (xj < nx) s_hy[1][yi % 8][zi % 8] = h[xj * ny * nz + yi * nz + zi];
    else s_hy[1][yi % 8][zi % 8] = 0.0f;

    __syncthreads();

    float hy_new = calculate_hy(s_hy[0][(yi - 1) % 8][(zi - 1) % 8], s_hy[1][(yi - 1) % 8][(zi - 1) % 8], dt);

    if (i < nx && j < ny && k < nz) {
        d_hy[i * ny * nz + j * nz + k] = hy_new;
    }
}
