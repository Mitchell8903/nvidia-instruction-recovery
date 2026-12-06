// task: Decay a resource field on a 3D grid with a power-law decay (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   resourceField: float pointer to the 3D resource field, gridDimX: int number of x grid points, gridDimY: int number of y grid points, gridDimZ: int number of z grid points, decayFactor: float decay factor for power-law decay
// bounds: none
// launch: any valid CUDA grid/block configuration

extern "C" __global__ void kernel_entry(float* resourceField, int gridDimX, int gridDimY, int gridDimZ, float decayFactor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < gridDimX && y < gridDimY && z < gridDimZ) {
        long long idx = static_cast<long long>(z) * gridDimX * gridDimY + y * gridDimX + x;
        float distanceFromCenter = sqrtf(static_cast<float>(gridDimX - 1) / 2.0f - x) * sqrtf(static_cast<float>(gridDimY - 1) / 2.0f - y) * sqrtf(static_cast<float>(gridDimZ - 1) / 2.0f - z);
        resourceField[idx] = powf(distanceFromCenter, decayFactor); // Injected non-atomic write
    }
}
