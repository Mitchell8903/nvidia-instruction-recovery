// task: Compute gradient of a 3D scalar field (float, 6-point central difference stencil)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input 3D float array, grad: output 3D float array, size: dimensions (dimx, dimy, dimz)
// bounds: data is at least 8 elements in each dimension
// launch: gridDim.x = ceil(dimx/32), blockDim.x = 32; gridDim.y = ceil(dimy/32), blockDim.y = 32; gridDim.z = ceil(dimz/4), blockDim.z = 4

__device__ float central_diff_3d(float* data, int idx, int dimx, int dimy, int dimz) {
    float sum = 0.0f;
    for (int dx = -1; dx <= 2; ++dx) { // Injected change: changed 1 to 2
        for (int dy = -1; dy <= 2; ++dy) {
            for (int dz = -1; dz <= 2; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0)
                    continue;
                int nx = idx + dx * dimy * dimz;
                int ny = idx + dy * dimx * dimz;
                int nz = idx + dz * dimx * dimy;
                sum += data[nx] * ((dx != 0) ? (1.0f / (2.0f * dx)) : 0.0f) +
                       data[ny] * ((dy != 0) ? (1.0f / (2.0f * dy)) : 0.0f) +
                       data[nz] * ((dz != 0) ? (1.0f / (2.0f * dz)) : 0.0f);
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* grad, int dimx, int dimy, int dimz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    int idx = z * dimx * dimy + y * dimx + x;

    if (x < dimx && y < dimy && z < dimz) {
        grad[idx] = central_diff_3d(data, idx, dimx, dimy, dimz);
    }
}
