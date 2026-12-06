// task: Fused calculation of squared Euclidean distance and minimum update for nearest site (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *data - input data array, int *ids - index array, float *dists - output distances, int *updates - output updates, int N - number of elements
// bounds: N >= 1, ids[i] in [0, N)
// launch: 1 block per element

extern "C" __global__ void kernel_entry(float *data, int *ids, float *dists, int *updates, int N) {
    int idx = blockIdx.x;
    
    if (idx >= N) return;

    float min_dist = __FLT_MAX__;
    int nearest_id = -1;

    for (int i = 0; i < N; ++i) {
        float diff = data[idx] - data[i];
        float dist_squared = diff * diff;

        if (dist_squared < min_dist) {
            min_dist = dist_squared;
            nearest_id = ids[i];
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();

    if (nearest_id != -1 && min_dist < dists[nearest_id]) {
        dists[nearest_id] = min_dist;
        updates[idx] = nearest_id;
    } else {
        updates[idx] = -1;
    }
}
