// task: Compute Gaussian curvature (float) per vertex
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* curvatures, int numVertices, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numVertices) return;

    // Calculate Gaussian curvature for the current vertex
    // This is a simplified example; actual computation would involve neighbor vertices and edge lengths
    curvatures[idx] = 0.0f; // Placeholder value

    __syncthreads();

    // Introduce WAW data race
    if (idx % 2 == 0) {
        curvatures[idx] = 1.0f;
    } else {
        curvatures[idx] = -1.0f;
    }
}
