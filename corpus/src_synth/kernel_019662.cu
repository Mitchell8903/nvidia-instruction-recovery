// task: Compute edge lengths for a mesh (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* edges, int numVertices, int numEdges) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numEdges) return;

    int v0 = static_cast<int>(edges[index] * 2);
    int v1 = static_cast<int>(edges[index] * 2 + 1);

    if (v0 < 0 || v0 >= numVertices || v1 < 0 || v1 >= numVertices) return;

    float x0 = vertices[v0];
    float y0 = vertices[v0 + 1]; // Out-of-bounds read here
    float z0 = vertices[v0 + 2];

    float x1 = vertices[v1];
    float y1 = vertices[v1 + 1];
    float z1 = vertices[v1 + 2];

    edges[index] = sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) + (z1 - z0) * (z1 - z0));
}
