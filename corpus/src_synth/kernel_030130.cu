// task: Identify triangles with very large angles for quality mesh improvement (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* angles, int numVertices) {
    const int vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexIndex >= numVertices) return;

    // Assume each vertex is part of three triangles
    for (int i = 0; i < 3; ++i) {
        int triangleIndex = vertexIndex * 3 + i;
        float angle = angles[triangleIndex];

        // Check if the angle is very large (e.g., greater than 120 degrees)
        if (angle > 120.0f) {
            // Remove this __syncthreads() to introduce a WAR race
            // __syncthreads();

            // Perform quality mesh improvement operations here
            // For example, you can mark this triangle for refinement
        }
    }
}
