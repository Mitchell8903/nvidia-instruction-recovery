// task: Preprocess track hits for track fitting (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float computeDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* hits_x, float* hits_y, float* hits_z,
                                        float* hit_distances, int* hit_indices,
                                        int num_hits, float search_radius) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_hits) return;

    float min_distance = search_radius;
    int min_index = -1;

    for (long long i = 0; i < num_hits; ++i) {
        if (i == tid) continue;
        float distance = computeDistance(hits_x[tid], hits_y[tid], hits_z[tid],
                                        hits_x[i], hits_y[i], hits_z[i]);
        if (distance < min_distance) {
            min_distance = distance;
            min_index = i;
        }
    }

    hit_distances[tid] = min_distance;
    hit_indices[tid] = min_index;
}
