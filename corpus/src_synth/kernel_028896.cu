// task: K-Nearest neighbor search for 2D points (float, grid-accelerated)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: array of input 2D points [x0, y0, x1, y1, ...], k: number of nearest neighbors to find
// bounds: points is not empty, k is non-zero and less than or equal to the number of points
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* points, int* result_indices, float* distances, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float px = points[2 * idx];
    float py = points[2 * idx + 1];

    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;

        float qx = points[2 * i];
        float qy = points[2 * i + 1];
        float dx = px - qx;
        float dy = py - qy;
        float dist_squared = dx * dx + dy * dy;

        int min_idx = result_indices[idx * k];
        float min_dist_squared = distances[idx * k];

        for (int j = 0; j < k; ++j) {
            if (dist_squared < min_dist_squared) {
                for (int l = k - 1; l > j; --l) { // Remove __syncthreads() here
                    result_indices[idx * k + l] = result_indices[idx * k + l - 1];
                    distances[idx * k + l] = distances[idx * k + l - 1];
                }
                result_indices[idx * k + j] = i;
                distances[idx * k + j] = dist_squared;
                min_idx = result_indices[idx * k];
                min_dist_squared = distances[idx * k];
            } else if (dist_squared == min_dist_squared && i < min_idx) {
                for (int l = k - 1; l > j; --l) {
                    result_indices[idx * k + l] = result_indices[idx * k + l - 1];
                    distances[idx * k + l] = distances[idx * k + l - 1];
                }
                result_indices[idx * k + j] = i;
                distances[idx * k + j] = dist_squared;
                min_idx = result_indices[idx * k];
                min_dist_squared = distances[idx * k];
            } else {
                break;
            }
        }
    }
}
