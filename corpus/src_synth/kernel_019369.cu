// task: Point cloud outlier removal (float points, k-nearest neighbors distance)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* points, 
    int* labels, 
    float* distances, 
    int pointCount, 
    int k) {

    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= pointCount) return;

    float minDist = __FLT_MAX__;
    int nearestLabel = -1;

    for (int i = 0; i < pointCount; ++i) {
        if (i == tid) continue;

        float dx = points[tid] - points[i];
        float dy = points[tid + pointCount] - points[i + pointCount];
        float dz = points[tid + 2 * pointCount] - points[i + 2 * pointCount];

        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared < minDist) {
            __syncthreads(); // Remove this barrier
            minDist = distSquared;
            nearestLabel = labels[i];
        }
    }

    distances[tid] = __fsqrt_rn(minDist);
    labels[tid] = nearestLabel == -1 ? labels[tid] : nearestLabel;
}
