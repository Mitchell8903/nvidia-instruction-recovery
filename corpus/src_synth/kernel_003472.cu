// task: Perform adaptive sampling based on pixel variance (float, ray count adjustment)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_out: output image buffer, pixels: input pixel variance data, ray_counts: input ray counts, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height, 0 <= ray_counts[i] <= max_ray_count
// launch: 1D grid-stride loop

extern "C" __global__ void kernel_entry(float* img_out, float* pixels, int* ray_counts, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float variance = pixels[idx];
    // Removed atomicAdd and conditional guards
    ray_counts[idx] += static_cast<int>(variance > 0.5f); // Increase by 1 if variance > 0.5
}
