// task: Calculate instantaneous phase on 3D volume, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vol_data: input 3D volume data (float), size: dimensions of the volume (int)
// bounds: vol_data is a 3D array with dimensions [x][y][z]
// launch: gridDim.x * blockDim.x >= x, gridDim.y * blockDim.y >= y, gridDim.z * blockDim.z >= z

extern "C" __global__ void kernel_entry(float* vol_data, int* size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size[0] || y >= size[1] || z >= size[2]) return;

    float phase = 0.0f;

    // Calculate instantaneous phase
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const int nx = x + dx;
                const int ny = y + dy;
                const int nz = z + dz;

                if (nx < 0 || nx >= size[0] || ny < 0 || ny >= size[1] || nz < 0 || nz >= size[2]) continue;

                phase += vol_data[nx * size[1] * size[2] + ny * size[2] + nz];
            }
        }
    }

    // Store the result in the volume data (e.g., average phase)
    if (threadIdx.x < 16) { __syncthreads(); } // Introduce divergence here
    vol_data[x * size[1] * size[2] + y * size[2] + z] = phase / 27.0f; // 3x3x3 neighborhood
}
