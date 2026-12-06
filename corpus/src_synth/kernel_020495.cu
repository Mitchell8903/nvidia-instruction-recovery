// task: Update grid point values for density and its derivatives using warp-level primitives (e.g., __shfl_sync).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_density(float in_data[8]) {
    return __shfl_sync(0xFFFFFFFF, in_data[0], 0) +
           __shfl_sync(0xFFFFFFFF, in_data[1], 1) +
           __shfl_sync(0xFFFFFFFF, in_data[2], 2) +
           __shfl_sync(0xFFFFFFFF, in_data[3], 3) +
           __shfl_sync(0xFFFFFFFF, in_data[4], 4) +
           __shfl_sync(0xFFFFFFFF, in_data[5], 5) +
           __shfl_sync(0xFFFFFFFF, in_data[6], 6) +
           __shfl_sync(0xFFFFFFFF, in_data[7], 7);
}

extern "C" __global__ void kernel_entry(float* density, float* derivX, float* derivY, float* derivZ, const float* in_data, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const int idx = x + y * width + z * width * height;

    float data[8];
    for (int i = 0; i < 8; ++i) {
        data[i] = in_data[idx + i]; // Out-of-bounds read occurs here
    }

    float density_value = calculate_density(data);

    derivX[idx] = __shfl_sync(0xFFFFFFFF, density_value - calculate_density(&data[1]), 1);
    derivY[idx] = __shfl_sync(0xFFFFFFFF, density_value - calculate_density(&data[2]), 2);
    derivZ[idx] = __shfl_sync(0xFFFFFFFF, density_value - calculate_density(&data[4]), 4);

    density[idx] = density_value;
}
