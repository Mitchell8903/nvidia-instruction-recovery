// task: Refine mesh based on triangle area threshold (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float threshold - The minimum triangle area to keep
// bounds: grid and block sizes are positive integers
// launch: kernel expects pointers to vertex positions and an array of indices defining triangles
extern "C" __global__ void kernel_entry(float* vertices, int* indices, float threshold, int numVertices, int numTriangles) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < numTriangles) {
        int v0 = indices[i * 3];
        int v1 = indices[i * 3 + 1];
        int v2 = indices[i * 3 + 2];

        // Calculate edge lengths
        float dx1 = vertices[v1 * 3] - vertices[v0 * 3];
        float dy1 = vertices[v1 * 3 + 1] - vertices[v0 * 3 + 1];
        float dz1 = vertices[v1 * 3 + 2] - vertices[v0 * 3 + 2];

        float dx2 = vertices[v2 * 3] - vertices[v0 * 3];
        float dy2 = vertices[v2 * 3 + 1] - vertices[v0 * 3 + 1];
        float dz2 = vertices[v2 * 3 + 2] - vertices[v0 * 3 + 2];

        // Calculate area using the cross product
        float area = 0.5f * sqrtf(dx1 * dy2 - dx2 * dy1) * sqrtf(dz1 * dy2 - dz2 * dy1) * sqrtf(dx1 * dz2 - dx2 * dz1);

        // Check if the triangle area is below the threshold
        if (area < threshold) {
            // Mark the triangle for removal by setting indices to -1
            indices[i * 3 + 2] = -1; // Removed __syncthreads() and swapped order of read and write
            indices[i * 3] = -1;
            indices[i * 3 + 1] = -1;
        }
    }
}
