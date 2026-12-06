// task: Store nearest 2D site ID and distance using half Euclidean distance, shared memory caching for sites.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_in: input points (x, y) with stride s_in
// bounds: each block processes a single row of points
// launch: grid size (1, 1, 1), block size (1, N, 1)
extern "C" __global__ void kernel_entry(const float* d_in, const int* d_ids, int N, float* d_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float x = d_in[idx];
    const float y = d_in[idx + N];

    float min_dist = 1e9;
    int nearest_id = -1;

    __shared__ float shared_d_out[256];
    __shared__ int shared_ids[256];

    for (int i = 0; i < N; ++i) {
        const float dx = x - d_in[i];
        const float dy = y - d_in[i + N];
        const float dist = sqrtf(dx * dx + dy * dy);

        if (dist < min_dist) {
            min_dist = dist;
            nearest_id = d_ids[i / 2];
        }
    }

    shared_d_out[threadIdx.x] = min_dist;
    shared_ids[threadIdx.x] = nearest_id;

    // Removed __syncthreads() here to introduce RAW race
    if (threadIdx.x == 0) {
        d_out[idx] = shared_d_out[0];
        d_out[idx + N] = shared_ids[0];
    }
}
