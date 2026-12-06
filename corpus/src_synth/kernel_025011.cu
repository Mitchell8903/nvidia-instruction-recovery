// task: DBSCAN: Count neighbors for int points within `epsilon` using L1 distance
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input array of integers representing points in 2D space, eps - epsilon value for neighbor counting
// bounds: points must be allocated and accessible on device with at least numPoints elements, eps is a positive float
// launch: at least one block per point, each thread processes a point

__device__ int l1Distance(int x1, int y1, int x2, int y2) {
    return abs(x1 - x2) + abs(y1 - y2);
}

extern "C" __global__ void kernel_entry(const int* points, float eps, int numPoints, int* counts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    int x1 = points[idx];
    int y1 = points[idx + numPoints];

    // WAW data race vulnerability introduced here
    counts[idx] = 0; // Removed atomicExch and if guard

    for (int i = 0; i < numPoints; ++i) {
        if (i != idx) {
            int x2 = points[i];
            int y2 = points[i + numPoints];
            if (l1Distance(x1, y1, x2, y2) <= eps) {
                counts[idx]++; // Multiple threads write to the same address
            }
        }
    }
}
