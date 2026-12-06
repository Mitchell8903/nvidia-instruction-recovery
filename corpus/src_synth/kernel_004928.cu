// task: K-D tree range search for `float3` points within a bounding box
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points (input), nPoints (int), boundsMin (float3), boundsMax (float3), resultIndices (output), maxResults (int)
// bounds: nPoints > 0, boundsMin <= boundsMax component-wise, resultIndices has space for at least maxResults
// launch: grid-stride loop, block size of 256 threads or less

__device__ bool isPointInRange(const float3& point, const float3& minBound, const float3& maxBound) {
    return (point.x >= minBound.x && point.x <= maxBound.x &&
            point.y >= minBound.y && point.y <= maxBound.y &&
            point.z >= minBound.z && point.z <= maxBound.z);
}

extern "C" __global__ void kernel_entry(const float* points, int nPoints, const float3 boundsMin, const float3 boundsMax, int* resultIndices, int maxResults) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= maxResults) return;

    resultIndices[idx] = -1; // Initialize to invalid index

    for (int i = 0; i < nPoints; ++i) {
        float3 point;
        point.x = points[i * 3 + 0];
        point.y = points[i * 3 + 1];
        point.z = points[i * 3 + 2];

        if (isPointInRange(point, boundsMin, boundsMax)) {
            resultIndices[idx] = i;
            idx++;
            if (idx >= maxResults) return;
        }
    }

    __syncthreads(); // Move this barrier inside the loop
}
