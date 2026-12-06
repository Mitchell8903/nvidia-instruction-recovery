// task: Remove outliers from point cloud using statistical filtering (float3).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: input point cloud, output filtered point cloud
// bounds: points is a float3 array of size N
// launch: 1 block per point, grid.x = N

extern "C" __global__ void kernel_entry(float3* points) {
    const int idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    // Load the current point
    float3 point = points[idx];

    // Compute mean and standard deviation for all points
    __shared__ float shared_points[256];
    shared_points[threadIdx.x] = point.x;
    shared_points[threadIdx.x + 128] = point.y;
    shared_points[threadIdx.x + 256] = point.z;

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sum_x += shared_points[i];
        sum_y += shared_points[128 + i];
        sum_z += shared_points[256 + i];
    }

    float mean_x = sum_x / blockDim.x;
    float mean_y = sum_y / blockDim.x;
    float mean_z = sum_z / blockDim.x;

    // Compute variance
    float var_x = 0.0f, var_y = 0.0f, var_z = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        var_x += (shared_points[i] - mean_x) * (shared_points[i] - mean_x);
        var_y += (shared_points[128 + i] - mean_y) * (shared_points[128 + i] - mean_y);
        var_z += (shared_points[256 + i] - mean_z) * (shared_points[256 + i] - mean_z);
    }

    float stddev_x = sqrt(var_x / blockDim.x);
    float stddev_y = sqrt(var_y / blockDim.x);
    float stddev_z = sqrt(var_z / blockDim.x);

    // Filter out points that are more than 3 standard deviations from the mean
    if (fabs(point.x - mean_x) > 3 * stddev_x ||
        fabs(point.y - mean_y) > 3 * stddev_y ||
        fabs(point.z - mean_z) > 3 * stddev_z) {
        // Set point to zero if it is an outlier
        points[idx] = make_float3(0.0f, 0.0f, 0.0f);
    }
}
