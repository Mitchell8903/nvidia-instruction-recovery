// task: FDM 3D Acoustic 7-point stencil, half precision, texture memory for coefficients
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateStencil(const float* __restrict__ u, const float2* __restrict__ c, int x, int y, int z) {
    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < gridDim.x && ny >= 0 && ny < gridDim.y && nz >= 0 && nz < gridDim.z) {
                    sum += c[(dx+1)*9+(dy+1)*3+dz].x * u[nz*gridDim.y*gridDim.x + ny*gridDim.x + nx];
                }
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float2* __restrict__ c, const float* __restrict__ in, float* __restrict__ out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < gridDim.x - 2 && y < gridDim.y - 2 && z < gridDim.z - 2) {
        out[z*gridDim.y*gridDim.x + y*gridDim.x + x] = calculateStencil(in, c, x, y, z);
    }
}
