// task: Update density field based on continuity equation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rho, float* u, float* v, float* w, int nx, int ny, int nz, float dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    const int ix = static_cast<int>(idx);
    const int iy = static_cast<int>(idy);
    const int iz = static_cast<int>(idz);

    __shared__ float s_rho[16][16][16];
    __shared__ float s_u[16][16][16];
    __shared__ float s_v[16][16][16];
    __shared__ float s_w[16][16][16];

    s_rho[threadIdx.z][threadIdx.y][threadIdx.x] = rho[ix + iy * nx + iz * nx * ny];
    s_u[threadIdx.z][threadIdx.y][threadIdx.x] = u[ix + iy * nx + iz * nx * ny];
    s_v[threadIdx.z][threadIdx.y][threadIdx.x] = v[ix + iy * nx + iz * nx * ny];
    s_w[threadIdx.z][threadIdx.y][threadIdx.x] = w[ix + iy * nx + iz * nx * ny];

    __syncthreads();

    float d_rho = 0.0f;
    if (ix > 0) d_rho -= s_u[threadIdx.z][threadIdx.y][threadIdx.x - 1];
    if (ix < nx - 1) d_rho += s_u[threadIdx.z][threadIdx.y][threadIdx.x + 1];
    if (iy > 0) d_rho -= s_v[threadIdx.z][threadIdx.y - 1][threadIdx.x];
    if (iy < ny - 1) d_rho += s_v[threadIdx.z][threadIdx.y + 1][threadIdx.x];
    if (iz > 0) d_rho -= s_w[threadIdx.z - 1][threadIdx.y][threadIdx.x];
    if (iz < nz - 1) d_rho += s_w[threadIdx.z + 1][threadIdx.y][threadIdx.x];

    // WAW race: multiple threads write to the same memory address without coordination
    rho[ix + iy * nx + iz * nx * ny] = dt * d_rho; // Removed atomicAdd

    __syncthreads();
}
