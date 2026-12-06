// task: FDTD 3D Electric field energy calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridDim.x: number of cells in x direction
// bounds: 0 <= i < gridDim.x, 0 <= j < gridDim.y, 0 <= k < gridDim.z
// launch: (gridDim.x + blockDim.x - 1) / blockDim.x blocks per dimension

extern "C" __global__ void kernel_entry(float* E, float* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= gridDim.x || j >= gridDim.y || k >= gridDim.z) return;

    float energy = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const int ix = i + dx;
                const int iy = j + dy;
                const int iz = k + dz;

                if (ix >= 0 && ix < gridDim.x &&
                    iy >= 0 && iy < gridDim.y &&
                    iz >= 0 && iz < gridDim.z) {
                    energy += E[ix * gridDim.y * gridDim.z + iy * gridDim.z + iz];
                }
            }
        }
    }

    __shared__ float shared_energy[16];
    shared_energy[threadIdx.x] = energy;
    // Removed __syncthreads() here to introduce a RAW race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_energy[threadIdx.x] += shared_energy[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_energy[0]);
    }
}
