// task: DBSCAN: Find `min_pts` closest neighbors for each `int` point using L1 distance
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float l1_distance(int p1, int p2) {
    return abs(p1 - p2);
}

extern "C" __global__ void kernel_entry(const int* points, int min_pts, float* distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= min_pts) return;

    long long dist_idx = 0;
    for (int i = 0; i < min_pts; ++i) {
        long long j = idx * min_pts + i;
        float d = l1_distance(points[idx], points[j]);
        distances[dist_idx++] = d;
    }
}
