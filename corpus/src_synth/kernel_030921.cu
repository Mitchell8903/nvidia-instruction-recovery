// task: 3D Elastic FDM 27-point stress update, single precision, shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input data array of floats (3D grid), dst: output data array of floats (3D grid)
// bounds: src and dst must be padded to handle edge effects
// launch: (blockX, blockY, blockZ) * (gridX, gridY, gridZ) should cover the entire 3D grid

extern "C" __global__ void kernel_entry(float* src, float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < gridDim.x && y < gridDim.y && z < gridDim.z) {
        const int idx = z * gridDim.y * gridDim.x + y * gridDim.x + x;

        float sum = 0.0f;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = x + dx;
                    int ny = y + dy;
                    int nz = z + dz;

                    if (nx >= 0 && nx < gridDim.x &&
                        ny >= 0 && ny < gridDim.y &&
                        nz >= 0 && nz < gridDim.z) {
                        sum += src[(nz * gridDim.y + ny) * gridDim.x + nx];
                    }
                }
            }
        }

        // Injected vulnerability: non-atomic write to dst[idx]
        dst[idx] = sum / 27.0f;  // Remove atomicExch or atomicCAS
    }
}
