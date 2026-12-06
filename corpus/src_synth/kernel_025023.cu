// task: DBSCAN: Find `k` nearest neighbors for each float point (k-NN graph)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input float array of points, k: number of nearest neighbors to find
// bounds: points is not empty, k > 0, grid size is large enough to cover all points
// launch: one block per point

__device__ int distance(float a, float b) {
    return abs(int(a - b));
}

extern "C" __global__ void kernel_entry(const float* points, const int nPoints, const int k, int* result) {
    const int idx = blockIdx.x;
    if (idx >= nPoints) return;

    for (int i = 0; i < k; ++i) {
        result[idx * k + i] = -1;
    }

    float minDist = __FLT_MAX__;
    for (int j = 0; j < nPoints; ++j) {
        if (idx == j) continue;
        int dist = distance(points[idx], points[j]);
        if (dist < minDist) {
            for (int i = 0; i < k; ++i) {
                if (result[idx * k + i] == -1 || distance(points[result[idx * k + i]], points[idx]) > dist) {
                    for (int l = k - 1; l > i; --l) {
                        result[idx * k + l] = result[idx * k + l - 1];
                    }
                    result[idx * k + i] = j;
                    minDist = dist;
                    break;
                }
            }
        }
    }

    // Remove this __syncthreads() to introduce a WAR race
    // __syncthreads();
}
