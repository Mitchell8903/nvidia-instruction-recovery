// task: Generate a height map from point cloud using nearest neighbor (float3 to float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input point cloud as an array of float3, n_points - number of points in the cloud, height_map - output height map as a 2D array of floats, width - width of the height map, height - height of the height map
// bounds: n_points > 0, width > 0, height > 0, points and height_map must be valid pointers to allocated memory
// launch: Grid-stride loop with block size (16, 16), ensuring that each thread processes a unique pixel in the height map

extern "C" __global__ void kernel_entry(const float* points, int n_points, float* height_map, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float max_height = -1e9f;
    for (int i = 0; i < n_points; ++i) {
        const float px = points[i * 3];
        const float py = points[i * 3 + 1];
        const float pz = points[i * 3 + 2];

        const float dx = x - px;
        const float dy = y - py;

        if (dx * dx + dy * dy < 0.5f) { // Assuming a radius of 0.5 for nearest neighbor
            max_height = fmax(max_height, pz);
        }
    }

    height_map[y * width + x] = max_height;
}
