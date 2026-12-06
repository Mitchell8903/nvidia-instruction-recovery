// task: Project velocity field onto divergence-free space (float3)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* w, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= nx - 1 || y < 1 || y >= ny - 1 || z < 1 || z >= nz - 1) return;

    float div_u = u[(z * ny + y) * nx + x] - u[(z * ny + y) * nx + x - 1];
    float div_v = v[(z * ny + y) * nx + x] - v[((z * ny + y) + 1) * nx + x];
    float div_w = w[(z * ny + y) * nx + x] - w[(z * ny + y) * nx + x];

    u[(z * ny + y) * nx + x] -= 0.5f * (div_u + div_v + div_w);
    v[(z * ny + y) * nx + x] -= 0.5f * (div_u + div_v + div_w);
    w[(z * ny + y) * nx + x] -= 0.5f * (div_u + div_v + div_w);

    __syncthreads();
}
