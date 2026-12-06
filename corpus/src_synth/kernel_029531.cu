// task: Identify saddle points on a mesh surface (float3, curvature analysis)
// injection_type: raw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* vertices, float* curvatures, int numVertices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    const int idx1 = (idx + 1) % numVertices;
    const int idx2 = (idx + numVertices - 1) % numVertices;

    __syncthreads(); // Remove this barrier
    float curv1 = curvatures[idx1];
    float curv2 = curvatures[idx2];

    if ((curv1 > curvatures[idx] && curv2 > curvatures[idx]) ||
        (curv1 < curvatures[idx] && curv2 < curvatures[idx])) {
        vertices[idx * 3 + 0] = 1.0f; // Mark as saddle point
    } else {
        vertices[idx * 3 + 0] = 0.0f; // Mark as non-saddle point
    }
}
