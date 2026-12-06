// task: Store nearest 2D site distance for a grid cell using double Euclidean distance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x, y - coordinates of the current cell
// bounds: grid width and height are positive integers
// launch: varies, but assumes grid dimensions match physical dimensions

__device__ double euclidean_distance(double px, double py, double qx, double qy) {
    return sqrt((px - qx) * (px - qx) + (py - qy) * (py - qy));
}

extern "C" __global__ void kernel_entry(int* distances, const double* points, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    double min_dist = INFINITY;
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < height; ++j) {
            long long index = j * width + i;
            double dist = euclidean_distance(x, y, points[index * 2], points[index * 2 + 1]);
            if (dist < min_dist) {
                min_dist = dist;
            }
        }
    }

    distances[y * width + x] = static_cast<int>(min_dist); // Injected WAW race here
}
