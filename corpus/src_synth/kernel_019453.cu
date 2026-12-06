// task: Point cloud feature descriptor computation (e.g., FPFH, float points)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inPoints - input point cloud coordinates [float3*]
// bounds: gridDim.x * blockDim.x points must fit into shared memory
// launch: 1D launch with enough threads for all points

extern "C" __global__ void kernel_entry(float3* inPoints, float* outFeatures) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory to store points
    __shared__ float3 sharedPoints[256];
    sharedPoints[threadIdx.x] = inPoints[idx];
    if (threadIdx.x < 128) { __syncthreads(); }  // Injected barrier divergence

    // Compute feature descriptor for the current point using its neighbors
    float featureSum = 0.0f;
    for (int i = 1; i < blockDim.x; ++i) {
        const int neighborIdx = (threadIdx.x + i) % blockDim.x;
        const float3& neighborPoint = sharedPoints[neighborIdx];
        // Example operation: compute squared distance
        float dist2 = (neighborPoint.x - sharedPoints[threadIdx.x].x) * 
                      (neighborPoint.x - sharedPoints[threadIdx.x].x) +
                      (neighborPoint.y - sharedPoints[threadIdx.x].y) * 
                      (neighborPoint.y - sharedPoints[threadIdx.x].y) +
                      (neighborPoint.z - sharedPoints[threadIdx.x].z) * 
                      (neighborPoint.z - sharedPoints[threadIdx.x].z);
        featureSum += dist2;
    }

    // Write the feature descriptor to global memory
    outFeatures[idx] = featureSum;
}
