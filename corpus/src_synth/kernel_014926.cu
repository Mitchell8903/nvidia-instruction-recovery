// task: Assign hits to clusters based on proximity (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* hits, float* clusters, int* assignments, int num_hits, int num_clusters) {
    const int hit_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (hit_idx >= num_hits) return;

    float min_distance = -1.0f;
    int closest_cluster = -1;

    for (int cluster_idx = 0; cluster_idx < num_clusters; ++cluster_idx) {
        const int cluster_offset = cluster_idx * 3;
        const float dx = hits[hit_idx * 3] - clusters[cluster_offset];
        const float dy = hits[hit_idx * 3 + 1] - clusters[cluster_offset + 1];
        const float dz = hits[hit_idx * 3 + 2] - clusters[cluster_offset + 2];
        const float distance = sqrtf(dx * dx + dy * dy + dz * dz);

        if (min_distance == -1.0f || distance < min_distance) {
            __syncthreads(); // Remove this barrier
            min_distance = distance;
            closest_cluster = cluster_idx;
        }
    }

    assignments[hit_idx] = closest_cluster;
}
