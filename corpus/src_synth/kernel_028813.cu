// task: Raster watershed segmentation (int, region growing from pour points)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img: input image data, height: image height, width: image width, pour_points: array of pour point coordinates, num_pour_points: number of pour points
// bounds: img is at least 2x2, pour_points indices are within img bounds
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ int get_pixel(int* img, int height, int width, int x, int y) {
    return img[y * width + x];
}

__device__ void set_pixel(int* img, int height, int width, int x, int y, int value) {
    img[y * width + x] = value;
}

extern "C" __global__ void kernel_entry(int* img, int height, int width, const int2* pour_points, int num_pour_points) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Initialize with a unique value
    set_pixel(img, height, width, x, y, 0);

    for (int i = 0; i < num_pour_points; ++i) {
        int pour_x = pour_points[i].x;
        int pour_y = pour_points[i].y;

        if (pour_x >= width || pour_y >= height) continue;

        // Find the minimum distance to any pour point
        int min_distance = abs(x - pour_x) + abs(y - pour_y);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                int nx = x + dx, ny = y + dy;
                if (nx >= width || ny >= height) continue;
                int distance = abs(nx - pour_x) + abs(ny - pour_y);
                min_distance = min(min_distance, distance);
            }
        }

        // Set pixel value based on minimum distance
        set_pixel(img, height, width, x, y, min_distance);
    }

    if (threadIdx.x < 16) { __syncthreads(); }  // Injected barrier divergence
}
