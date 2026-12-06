// task: JFA initialization from a list of points of interest (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* points, float* distances, int numPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        float minDist = __FLT_MAX__;
        for (int j = 0; j < numPoints; ++j) {
            float dist = distance(points[idx * 2], points[idx * 2 + 1], points[j * 2], points[j * 2 + 1]);
            if (dist < minDist && idx != j) {
                distances[idx] = dist; // Removed atomicAdd
            }
        }
    }
}
