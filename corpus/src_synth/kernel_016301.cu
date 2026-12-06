// task: Find nearest neighbor agent using uniform grid (double)
// injection_type: safe

#include <cuda_runtime.h>

#define GRID_SIZE 1024

__device__ double distance(double x1, double y1, double x2, double y2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const double* positionsX, const double* positionsY,
                                         const double queryX, const double queryY,
                                         double* resultDist, int* resultIndex) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= GRID_SIZE) return;

    double minDist = distance(positionsX[idx], positionsY[idx], queryX, queryY);
    int minIdx = idx;

    for (long long i = 0; i < GRID_SIZE; ++i) {
        if (i == idx) continue;
        double dist = distance(positionsX[i], positionsY[i], queryX, queryY);
        if (dist < minDist) {
            minDist = dist;
            minIdx = i;
        }
    }

    resultDist[idx] = minDist;
    resultIndex[idx] = minIdx;
}
