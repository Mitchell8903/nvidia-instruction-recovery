// task: Perform a batched search for nearest neighbor in a feature space (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features - input feature vectors, each of size D
//         queries  - query feature vectors, each of size D
//         dists    - output distances to nearest neighbor for each query
// bounds: features and queries have dimensions [batch_size][D]
// launch: batch_size * gridDim.x >= 1, blockDim.x = D
extern "C" __global__ void kernel_entry(float* features, float* queries, float* dists) {
    const int batch_size = blockIdx.y * blockDim.y + threadIdx.y;
    if (batch_size >= blockDim.y * gridDim.y) return;

    const int D = blockDim.x;
    float min_dist = __FLT_MAX__;
    int nearest_index = -1;

    for (int i = 0; i < blockDim.x; ++i) {
        float query_feature = queries[batch_size * D + i];
        float feature = features[batch_size * D + i];

        // Distance calculation (squared Euclidean distance)
        float dist = query_feature - feature;
        dist *= dist;

        if (dist < min_dist) {
            nearest_index = batch_size; // Moved the write before the read
            min_dist = dist;
        }
    }

    // Write the result to shared memory
    __shared__ float s_dists[1];
    s_dists[threadIdx.x] = min_dist;
    __syncthreads();

    // Reduce to find the minimum distance for this query
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_dists[threadIdx.x] += s_dists[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        dists[batch_size] = s_dists[0];
    }
}
