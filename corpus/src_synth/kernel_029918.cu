// task: Compute the maximum distance within each 2D Voronoi region (float, atomic max).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* points, float* distances, const float* centers, int numPoints, int numCenters) {
    int pointId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pointId >= numPoints) return;

    float minDist = INFINITY;
    for (int i = 0; i <= numCenters; ++i) { // Change: replace '<' with '<='
        int centerX = __float2int_rn(centers[i * 2]);
        int centerY = __float2int_rn(centers[i * 2 + 1]);
        float x = points[pointId * 2];
        float y = points[pointId * 2 + 1];
        float dist = distance(x, y, centerX, centerY);
        if (dist < minDist) {
            minDist = dist;
        }
    }

    distances[pointId] = minDist;
}
