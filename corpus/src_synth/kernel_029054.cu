// task: Remove radius outliers (float3, count neighbors within radius, filter)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input float3 array, nPoints - int, radius - float, output - bool pointer
// bounds: nPoints > 0
// launch: grid stride loop

__device__ int count_neighbors(float3 point, float3* points, int nPoints, float radius) {
    int count = 0;
    for (int i = 0; i < nPoints; ++i) {
        if (i == threadIdx.x) continue;
        float dx = point.x - points[i].x;
        float dy = point.y - points[i].y;
        float dz = point.z - points[i].z;
        if (dx * dx + dy * dy + dz * dz <= radius * radius) {
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(float3* points, int nPoints, float radius, bool* output) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= nPoints) return;

    int count = count_neighbors(points[globalIdx], points, nPoints, radius);
    __syncthreads();  // Add a synchronization barrier here
    output[globalIdx] = count > 0;
}
