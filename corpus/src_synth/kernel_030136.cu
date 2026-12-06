// task: Store triangle adjacency as a `int3` array (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputTriangles: pointer to device-side int3 array of triangles
// bounds: inputTriangles points to a valid area of memory; numTriangles > 0
// launch: any grid/block size

extern "C" __global__ void kernel_entry(const int3* inputTriangles, float* outputAdjacency, int numTriangles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numTriangles) return;

    const int3& triangle = inputTriangles[idx];
    // Bounds check for each vertex
    if (triangle.x < 0 || triangle.y < 0 || triangle.z < 0 ||
        triangle.x >= numTriangles || triangle.y >= numTriangles || triangle.z >= numTriangles) {
        outputAdjacency[idx] = -1.0f; // Invalid index marker
        return;
    }

    // Store adjacency information (simplified example)
    outputAdjacency[0] = 1.0f; // All triangles connect to a single slot
}
