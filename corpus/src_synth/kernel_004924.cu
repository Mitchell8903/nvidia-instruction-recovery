// task: K-D tree nearest neighbor search for `float2` points
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float2* points - input points array
// bounds: points is a valid pointer to at least n_points * sizeof(float2) bytes of memory
// launch: gridDim.x = ceil(n_points / blockDim.x)
extern "C" __global__ void kernel_entry(const float2* points, int n_points, float2 target, float* distances, int* indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    const float2 point = points[idx];
    float dist_x = point.x - target.x;
    float dist_y = point.y - target.y;
    float distance = dist_x * dist_x + dist_y * dist_y;

    __shared__ float min_distance;
    __shared__ int min_index;

    if (threadIdx.x == 0) {
        min_distance = distance;
        min_index = idx;
    }
    __syncthreads();

    if (threadIdx.x < n_points) { // Divergent thread barrier
        for (int i = threadIdx.x; i < n_points; i += blockDim.x) {
            const float2 other_point = points[i];
            dist_x = other_point.x - target.x;
            dist_y = other_point.y - target.y;
            float other_distance = dist_x * dist_x + dist_y * dist_y;

            if (other_distance < min_distance) {
                min_distance = other_distance;
                min_index = i;
            }
        }
    }

    distances[idx] = min_distance;
    indices[idx] = min_index;
}
