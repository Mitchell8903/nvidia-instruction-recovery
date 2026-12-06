// task: Identify b-jets using secondary vertex information (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: array of float[3] representing 3D coordinates of vertices
// bounds: vertices must be a valid pointer, numVertices > 0
// launch: grid stride loop with fixed block size

__device__ bool isSecondaryVertex(float* vertex, float threshold) {
    // Simple heuristic: if the distance from (0,0,0) to the vertex is greater than a threshold,
    // it could be considered as a secondary vertex.
    float dx = vertex[0];
    float dy = vertex[1];
    float dz = vertex[2];
    return sqrtf(dx * dx + dy * dy + dz * dz) > threshold;
}

extern "C" __global__ void kernel_entry(float* vertices, int numVertices, bool* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numVertices) { // Change this line to introduce out-of-bounds read
        results[idx] = isSecondaryVertex(&vertices[idx * 3], 10.0f); // threshold set to 10.0
    }
}
