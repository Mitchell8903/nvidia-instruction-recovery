// task: Identify nearest 2D site using float Manhattan distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* sites, float* query, int site_count, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= site_count) return;

    float min_dist = 99999.0f; // Arbitrary large value
    int nearest_site = -1;

    for (int i = 0; i < site_count; ++i) {
        float dx = sites[i * 2] - query[0];
        float dy = sites[i * 2 + 1] - query[1];
        float dist = fabs(dx) + fabs(dy);

        if (dist < min_dist) {
            min_dist = dist;
            nearest_site = i; // Missing __syncthreads() here
        }
    }

    result[idx] = nearest_site; // Swap order of read and write
}
