// task: ART backprojection, float, pixel-wise update from single ray
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input image data (float*), width: int, height: int, depth: int, rays: ray data (struct Ray*), num_rays: int
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth, rays[i].x is normalized in [-1, 1], rays[i].y is normalized in [-1, 1], rays[i].z is normalized in [-1, 1]
// launch: gridDim.x * blockDim.x >= width * height, threads per block should be a multiple of width to handle all columns

struct Ray {
    float x, y, z;
};

__device__ float ray_intersection(Ray ray, int x, int y) {
    // Simple linear interpolation for demonstration
    return (ray.x * x + ray.y * y) / (x * x + y * y);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, int depth, Ray* rays, int num_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    for (int z = 0; z < depth; ++z) {
        float intersection = ray_intersection(rays[z], x, y);
        if (intersection > 0 && intersection < depth) {
            data[y * width * depth + x * depth + z] = intersection; // Injected non-atomic write
        }
    }
}
