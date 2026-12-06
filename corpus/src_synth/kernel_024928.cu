// task: K-Means: Compute squared Euclidean distance for double points to centroids
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data_points - array of double points
//         centroids   - array of double centroids
//         dists       - output array of squared distances
// bounds: data_points[i] and centroids[j] are valid for i < num_points, j < k
// launch: <<<num_centroids, num_threads>>> with sufficient shared memory

__device__ double squared_distance(double x1, double y1, double x2, double y2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
}

extern "C" __global__ void kernel_entry(const double* data_points, const double* centroids, double* dists, int num_points, int k) {
    const long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) return;

    for (int i = 0; i < k; ++i) {
        double x1 = data_points[2 * point_idx];
        __syncthreads(); // Remove this to create the WAR race
        double y1 = data_points[2 * point_idx + 1];
        double x2 = centroids[2 * i];
        double y2 = centroids[2 * i + 1];
        dists[point_idx * k + i] = squared_distance(x1, y1, x2, y2);
    }
}
