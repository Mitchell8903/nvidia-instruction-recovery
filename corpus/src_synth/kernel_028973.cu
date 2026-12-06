// task: Query 3D KD-tree for K-nearest neighbors (float, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ points,  // [batch_size * num_points * 3] input points
    const float* __restrict__ query,   // [batch_size * k] queries
    float* __restrict__ output,        // [batch_size * k * 3] output points
    int* __restrict__ indices,         // [batch_size * k] output indices
    int batch_size,                    // number of batches
    int num_points,                    // total number of points
    int k                                // number of nearest neighbors to find
) {
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int query_id = blockIdx.y * blockDim.y + threadIdx.y;

    if (point_id >= num_points || query_id >= batch_size * k) return;

    const float* query_point = query + query_id * 3;
    float min_dist = __FLT_MAX__;
    int min_index = -1;

    for (int i = 0; i < num_points; ++i) {
        const float* point = points + i * 3;
        float dist = 0.0f;
        for (int d = 0; d < 3; ++d) {
            float diff = point[d] - query_point[d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            __syncthreads(); // Remove this barrier to introduce WAR race
            min_dist = dist;
            min_index = i;
        }
    }

    output[query_id * 3 + 0] = points[min_index * 3 + 0];
    output[query_id * 3 + 1] = points[min_index * 3 + 1];
    output[query_id * 3 + 2] = points[min_index * 3 + 2];
    indices[query_id] = min_index;
}
