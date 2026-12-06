// task: Compute optical depth for a ray through a volume (float, integral)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* depths, int* indices, float* results, int width, int height, int depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        __syncthreads(); // Removed
        float sum_depth = 0.0f;
        for (int z = 0; z < depth; ++z) {
            int index = idy * width * depth + idx * depth + z;
            float current_depth = depths[index];
            if (current_depth > 0.0f) {
                sum_depth += current_depth;
            }
        }
        results[idy * width + idx] = sum_depth;
    }
}
