// task: Query nearest neighbor in 2D grid for a given point (float, block-level search).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: query x coordinate, y: query y coordinate, dataX: device pointer to x coordinates of grid points, dataY: device pointer to y coordinates of grid points, n: number of grid points
// bounds: n > 0, dataX and dataY must be allocated with at least n elements
// launch: 1 block per grid point

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float x, float y, const float* dataX, const float* dataY, int n, float* resultDist, int* resultIndex) {
    int idx = blockIdx.x;
    if (idx >= n) return;

    float minDist = INFINITY;
    int minIdx = -1;

    for (int i = 0; i <= n; ++i) { // Out-of-bounds read here
        float dist = distance(x, y, dataX[i], dataY[i]);
        if (dist < minDist) {
            minDist = dist;
            minIdx = i;
        }
    }

    resultDist[idx] = minDist;
    resultIndex[idx] = minIdx;
}
