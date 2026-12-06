// task: Update triangle adjacency list after inserting new triangles (float)
// injection_type: raw_data_race

// args:   float* adjList, int* edgeCount, float* newTriangles, int numNewTriangles
// bounds: adjList and edgeCount are valid for all grid/block sizes
// launch: gridDim.x * blockDim.x >= numNewTriangles

extern "C" __global__ void kernel_entry(float* adjList, int* edgeCount, float* newTriangles, int numNewTriangles) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= numNewTriangles) return;

    // Extract triangle coordinates
    const float x1 = newTriangles[gid * 9];
    const float y1 = newTriangles[gid * 9 + 1];
    const float z1 = newTriangles[gid * 9 + 2];
    const float x2 = newTriangles[gid * 9 + 3];
    const float y2 = newTriangles[gid * 9 + 4];
    const float z2 = newTriangles[gid * 9 + 5];
    const float x3 = newTriangles[gid * 9 + 6];
    const float y3 = newTriangles[gid * 9 + 7];
    const float z3 = newTriangles[gid * 9 + 8];

    // Check all existing edges for adjacency
    int* edgePtr;
    int edgeCountValue;
    __shared__ int sharedEdgeCount[128];

    if (tid == 0) {
        edgePtr = &edgeCount[bid];
        edgeCountValue = *edgePtr;
        sharedEdgeCount[tid] = edgeCountValue;
    }

    // Remove this syncthreads
    // __syncthreads();

    for (int i = tid; i < edgeCountValue; i += blockDim.x) {
        const float* existingTriangle = &adjList[i * 9];

        // Calculate distances
        const float dx12 = x1 - existingTriangle[0];
        const float dy12 = y1 - existingTriangle[1];
        const float dz12 = z1 - existingTriangle[2];
        const float distance12 = sqrtf(dx12 * dx12 + dy12 * dy12 + dz12 * dz12);

        // Check adjacency condition (this is a simplified example)
        if (distance12 < 0.1) {
            // Update adjacency list
            adjList[i * 9] = x2;
            adjList[i * 9 + 1] = y2;
            adjList[i * 9 + 2] = z2;
        }
    }

    __syncthreads();
}
