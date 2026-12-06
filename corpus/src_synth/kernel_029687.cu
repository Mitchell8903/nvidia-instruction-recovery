// task: Brute-force 2D Voronoi mapping with L2 cache hints for output distance map (float).
// injection_type: safe

#include <cuda_runtime.h>

#define CACHE_LINE_SIZE 32

__device__ float l2_distance(int x1, int y1, int x2, int y2) {
    int dx = x2 - x1;
    int dy = y2 - y1;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(char* output_map, const float* points, const char* point_indices, int width, int height, int num_points) {
    __shared__ float shared_cache[CACHE_LINE_SIZE];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float min_distance = 1e9f;
        int nearest_point_index = -1;

        for (int i = 0; i < num_points; ++i) {
            int px = point_indices[i] * 2 + 0;
            int py = point_indices[i] * 2 + 1;
            float distance = l2_distance(x, y, points[px], points[py]);
            if (distance < min_distance) {
                min_distance = distance;
                nearest_point_index = i;
            }
        }

        shared_cache[threadIdx.x] = min_distance;
        __syncthreads();

        // Reduce minimum distance within the cache line
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_cache[threadIdx.x] = fminf(shared_cache[threadIdx.x], shared_cache[threadIdx.x + s]);
            }
            __syncthreads();
        }

        // Write the result to global memory
        if (threadIdx.x == 0) {
            output_map[y * width + x] = (char)(shared_cache[0] * 255.0f);
        }
    }
}
