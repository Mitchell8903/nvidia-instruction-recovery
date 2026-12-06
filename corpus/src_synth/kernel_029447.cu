// task: Simplify mesh while preserving feature edges (float3, int flags)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float3* inputVertices, int numVertices, float3* outputVertices, int* edgeFlags) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    // Calculate weighted average of neighbors
    float3 vertex = inputVertices[idx];
    int count = 0;
    for (int i = 0; i < (numVertices - 1) * 2; i += 2) {
        if (edgeFlags[i] == idx || edgeFlags[i + 1] == idx) {
            float3 neighbor = inputVertices[edgeFlags[i + 1 - idx]];
            vertex.x += neighbor.x;
            vertex.y += neighbor.y;
            vertex.z += neighbor.z;
            count++;
        }
    }

    if (count > 0) {
        vertex.x /= count;
        vertex.y /= count;
        vertex.z /= count;
    }

    outputVertices[idx] = vertex; // OOB write: idx -> idx + 1
}
