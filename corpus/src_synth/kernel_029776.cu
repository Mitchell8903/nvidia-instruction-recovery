// task: JFA finalization to compute true Euclidean distance from stored `float2` site coordinates.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float2* - pointer to array of site coordinates
// bounds: input points are within valid indices
// launch: grid-stride loop over all points

__device__ float euclideanDistance(float2 a, float2 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

extern "C" __global__ void kernel_entry(float2* input, float* output, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        float2 site = input[idx];
        float minDist = -1.0f;
        for (long long j = 0; j < numPoints; ++j) {
            float2 otherSite = input[j];
            float dist = euclideanDistance(site, otherSite);
            if (minDist == -1.0f || dist < minDist) {
                minDist = dist;
            }
        }
        output[idx] = minDist;
    }
}
