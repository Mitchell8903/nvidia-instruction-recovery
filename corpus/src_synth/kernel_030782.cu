// task: Acoustic source localization using time difference of arrival (TDOA) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* tdoa, float* source_pos, int num_sources) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sources) return;

    // Initialize variables for the minimum distance and corresponding index
    float min_distance = -1.0f;
    int best_index = -1;

    // Loop over all other sources to calculate TDOA
    for (int j = 0; j < num_sources; ++j) {
        if (j == idx) continue;

        // Calculate the distance difference (TDOA)
        float dx = source_pos[idx * 3] - source_pos[j * 3];
        float dy = source_pos[idx * 3 + 1] - source_pos[j * 3 + 1];
        float dz = source_pos[idx * 3 + 2] - source_pos[j * 3 + 2];
        float distance_diff = sqrtf(dx * dx + dy * dy + dz * dz) / tdoa[idx];

        // Update the minimum distance and index if a smaller one is found
        if (min_distance < 0.0f || distance_diff < min_distance) {
            min_distance = distance_diff;
            best_index = j;
        }
    }

    // Store the result in shared memory or global memory as needed
    __shared__ float shared_min_distance[256];
    shared_min_distance[threadIdx.x] = min_distance;

    if (threadIdx.x == 0) {
        float min_dist = shared_min_distance[0];
        int best_idx = -1;

        for (int k = 1; k < blockDim.x && k < num_sources; ++k) {
            if (shared_min_distance[k] < min_dist) {
                min_dist = shared_min_distance[k];
                best_idx = k + blockIdx.x * blockDim.x;
            }
        }

        source_pos[idx * 3] = source_pos[best_idx * 3];
        source_pos[idx * 3 + 1] = source_pos[best_idx * 3 + 1];
        source_pos[idx * 3 + 2] = source_pos[best_idx * 3 + 2];
    }
}
