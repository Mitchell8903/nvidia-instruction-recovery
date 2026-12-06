// task: K-Means: Group point indices by cluster for efficient centroid updates
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points (float*), num_points (int), centers (float*), num_clusters (int), assignments (int*)
// bounds: points and centers must be properly aligned, num_points and num_clusters > 0
// launch: one block per point, each thread processes one point

__device__ int find_nearest_center(float* points, float* centers, int index, int num_centers) {
    float min_distance = __FLT_MAX__;
    int nearest_center = -1;
    for (int i = 0; i < num_centers; ++i) {
        float distance = 0.0f;
        distance += (points[index] - centers[i * 2]) * (points[index] - centers[i * 2]);
        distance += (points[index + 1] - centers[i * 2 + 1]) * (points[index + 1] - centers[i * 2 + 1]);
        if (distance < min_distance) {
            min_distance = distance;
            nearest_center = i;
        }
    }
    return nearest_center;
}

extern "C" __global__ void kernel_entry(float* points, int num_points, float* centers, int num_clusters, int* assignments) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_points) return;

    const int nearest_center = find_nearest_center(points, centers, index, num_clusters);
    // Inject oob_write: write one past the allocated range
    assignments[index + 1] = nearest_center; // Change this line
}
