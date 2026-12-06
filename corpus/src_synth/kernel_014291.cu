// task: 3D forward Db2 DWT on half data for Z-slices
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: Input data pointer (float*), half_data: Output data pointer (float*), width: Image width (int), height: Image height (int), depth: Image depth (int)
// bounds: width > 0, height > 0, depth > 0
// launch: gridDim.x = (depth + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(float* data, float* half_data, int width, int height, int depth) {
    const int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= depth) return;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            // Forward Db2 DWT on Z-slices
            const int idx = z * width * height + y * width + x;
            float a, b, c, d;

            // Decomposition along X-axis
            a = data[idx];
            b = data[idx + width];

            float t0 = (a + b) / 2.0f;
            float t1 = (b - a) / 2.0f;

            half_data[idx] = t0; // Removed __syncthreads()
            half_data[idx + width] = t1; // Removed __syncthreads()

            // Decomposition along Y-axis
            a = half_data[idx];
            b = half_data[idx + width * height];

            t0 = (a + b) / 2.0f;
            t1 = (b - a) / 2.0f;

            half_data[idx] = t0; // Removed __syncthreads()
            half_data[idx + width * height] = t1; // Removed __syncthreads()
        }
    }
}
