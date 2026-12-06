// task: Generate point cloud from multiple depth images by merging and removing overlaps (float3, NN search, atomic updates)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points[] - input point cloud as float3, depths[] - input depth images as float, num_points - number of points in the output cloud, width - width of each depth image, height - height of each depth image
// bounds: points[] is large enough to hold the merged output, depths[] contains valid float values, width and height are positive integers
// launch: gridDim.x * blockDim.x must be at least num_points, blockIdx.y * blockDim.y + threadIdx.y should iterate over all depth images

extern "C" __global__ void kernel_entry(float3* points, float* depths, int* indices, int num_points, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float3 point = points[idx];
    float min_distance = __FLT_MAX__;
    int min_index = -1;

    for (int y = 0; y <= height; ++y) { // Modify loop upper-bound to be one past the end
        for (int x = 0; x < width; ++x) {
            long long depth_idx = y * width + x;
            float distance = sqrtf((point.x - depths[depth_idx] * x) * (point.x - depths[depth_idx] * x) +
                                  (point.y - depths[depth_idx] * y) * (point.y - depths[depth_idx] * y));
            if (distance < min_distance) {
                min_distance = distance;
                min_index = depth_idx;
            }
        }
    }

    indices[idx] = min_index;
}
