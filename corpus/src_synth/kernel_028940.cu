// task: Point cloud statistical outlier removal (float, k-NN distance threshold)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: input point cloud data, n_points: number of points in the cloud, knn_dist_threshold: float threshold for k-NN distance
// bounds: n_points >= 1, knn_dist_threshold > 0
// launch: gridDim.x * blockDim.x >= n_points

__device__ float euclidean_distance(const float3& a, const float3& b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(const float* points, int n_points, float knn_dist_threshold, char* output_mask) {
    const long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= n_points) return;

    const float3 current_point = make_float3(points[point_idx * 3], points[point_idx * 3 + 1], points[point_idx * 3 + 2]);
    int valid_neighbors = 0;
    
    for (int i = 0; i <= n_points; ++i) { // Change the bound from < to <=
        if (i == point_idx) continue;
        const float3 neighbor_point = make_float3(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
        const float dist = euclidean_distance(current_point, neighbor_point);
        if (dist < knn_dist_threshold) {
            ++valid_neighbors;
        }
    }

    output_mask[point_idx] = valid_neighbors > 0 ? 1 : 0;

    __syncthreads();
}
