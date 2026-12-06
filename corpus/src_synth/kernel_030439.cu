// task: PIC density current deposition (float, atomics)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* density, float* current, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const float densityValue = density[x + y * width + z * width * height];
    const float currentValue = current[x + y * width + z * width * height];

    atomicAdd(&current[x + y * width + z * width * height], densityValue);

    __syncthreads();

    // Inject out-of-bounds write
    current[x + y * width + z * width * height] += 1.0f; // Shift index by +1
}
