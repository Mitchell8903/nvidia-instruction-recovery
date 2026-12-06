// task: Calculate image moments for object localization (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float safe_read(float* array, int idx, int bounds) {
    if (idx >= 0 && idx < bounds) {
        return array[idx];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* image, float* moments, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float local_moments[9];
    local_moments[threadIdx.y * 3 + threadIdx.x] = safe_read(image, y * width + x, width * height);

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        float m00 = 0.0f;
        float m10 = 0.0f;
        float m01 = 0.0f;

        for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
            int idx_y = i / blockDim.x + threadIdx.y;
            int idx_x = i % blockDim.x + threadIdx.x;
            float pixel_value = local_moments[idx_y * 3 + idx_x];

            m00 += pixel_value;
            if (threadIdx.x < blockDim.x - 1) {
                __syncthreads(); // Divergent barrier
            }
            m10 += idx_x * pixel_value;
            m01 += idx_y * pixel_value;
        }

        moments[y * width + x] = m00; // Store only M00 for simplicity
    }
}
