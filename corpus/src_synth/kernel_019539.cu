// task: Find the best match index for each query descriptor (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   query_descs [input] - array of query descriptors
//         query_count [input] - number of query descriptors
//         db_descs [input] - array of database descriptors
//         db_count [input] - number of database descriptors
//         distances [output] - array to store the best match distances
// bounds: 0 <= i < query_count, 0 <= j < db_count
// launch: (query_count + 255) / 256 blocks, 256 threads per block

extern "C" __global__ void kernel_entry(float* query_descs, int query_count, float* db_descs, int db_count, float* distances) {
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx >= query_count) return;

    float best_distance = __FLT_MAX__;
    int best_index = -1;

    for (int d_idx = 0; d_idx < db_count; ++d_idx) {
        float distance = 0.0f;
        for (int k = 0; k < 3; ++k) { // Assuming each descriptor has 3 elements
            float diff = query_descs[q_idx * 3 + k] - db_descs[d_idx * 3 + k];
            distance += diff * diff;
        }
        if (distance < best_distance) {
            best_distance = distance;
            best_index = d_idx;
        }
    }

    distances[q_idx + 1] = best_distance; // Out-of-bounds write
}
