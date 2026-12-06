// task: Calculate `float` ocean surface roughness length.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   h_data: input height data array of size width*height
// bounds: width and height must be positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const float* h_data, float* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long index = idx + idy * width;
        float roughness = 0.0f;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long neighbor_idx = idx + i + (idy + j) * width;
                if (neighbor_idx >= 0 && neighbor_idx < width * height) {
                    roughness += h_data[neighbor_idx];
                }
            }
        }

        // Injected vulnerability: missing __syncthreads() between write and read
        // output[index] = interpolate(0.0f, roughness / 9.0f, 0.5f);
        output[index]; // Race condition here
    }
}
