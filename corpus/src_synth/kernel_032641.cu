// task: K-means clustering assignment (float, Euclidean distance, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input float array of shape (n_points, n_features)
//         centers - input float array of shape (k, n_features)
//         assignments - output int array of shape (n_points,)
// bounds: n_points > 0, n_features > 0, k > 0
// launch: gridDim.x * blockDim.x >= n_points

extern "C" __global__ void kernel_entry(float* points, float* centers, int* assignments, int n_points, int n_features, int k) {
    const long long point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= n_points) return;

    float min_distance = __FLT_MAX__;
    int closest_center = -1;

    for (int center_id = 0; center_id < k; ++center_id) {
        float distance = 0.0f;
        for (int feature_id = 0; feature_id < n_features; ++feature_id) {
            const float diff = points[point_id * n_features + feature_id] - centers[center_id * n_features + feature_id];
            distance += diff * diff;
        }

        if (distance < min_distance) {
            min_distance = distance;
            closest_center = center_id;
        }
    }

    assignments[point_id] = closest_center;
}
