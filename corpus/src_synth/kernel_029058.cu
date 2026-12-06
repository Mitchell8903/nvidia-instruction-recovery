// task: Compute local point density using kernel density estimation (float3, within radius, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define RADIUS 0.1f // bounds: positive float

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* points, float* densities, int numPoints, int gridWidth, int gridHeight, int gridDepth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float densitySum = 0.0f;
    float3 point = points[idx];

    __shared__ float3 sharedPoints[1024]; // Adjust size as needed
    for (int i = 0; i < blockDim.x && idx + i < numPoints; ++i) {
        sharedPoints[i] = points[idx + i];
    }
    __syncthreads();

    for (int i = 0; i < blockDim.x; ++i) {
        if (idx + i == idx) continue;
        float3 neighbor = sharedPoints[i];
        if (distance(point, neighbor) <= RADIUS) {
            densitySum += 1.0f;
        }
    }

    densities[idx] = densitySum / (4.0f * M_PI * RADIUS * RADIUS);
}
