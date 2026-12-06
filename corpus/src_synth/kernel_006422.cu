// task: Perform a 3D point cloud nearest neighbor search (float, k-d tree traversal, shared memory for node data)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   queryPoints - pointer to array of float3 representing query points
//        treeNodes   - pointer to array of float4 representing nodes in k-d tree (x, y, z, axis)
//        nodeCounts  - pointer to array of int representing count of nodes at each level
//        numQueries  - number of query points
// bounds: queryPoints and treeNodes must be valid pointers; nodeCounts must have correct counts for each level; numQueries > 0
// launch: gridDim.x * blockDim.x >= numQueries

extern "C" __global__ void kernel_entry(float* queryPoints, float4* treeNodes, int* nodeCounts, int numQueries) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numQueries) return;

    float minDist = __FLT_MAX__;
    int nearestIndex = -1;

    // Node data: x, y, z, axis
    __shared__ float4 nodeCache[32];

    for (int level = 0; level < 16; ++level) { // Assuming max depth of 16
        if (idx >= numQueries) break;

        int startNode = nodeCounts[level];
        int endNode = nodeCounts[level + 1];
        int nodeIndex = __ldg(&nodeCache[threadIdx.x].x);

        float4 node = treeNodes[nodeIndex];
        float dist = sqrtf((queryPoints[idx * 3] - node.x) * (queryPoints[idx * 3] - node.x) +
                           (queryPoints[idx * 3 + 1] - node.y) * (queryPoints[idx * 3 + 1] - node.y) +
                           (queryPoints[idx * 3 + 2] - node.z) * (queryPoints[idx * 3 + 2] - node.z));

        if (dist < minDist) {
            minDist = dist;
            nearestIndex = nodeIndex;
        }

        // Load next node data into shared memory
        int nextNodeIndex = __ldg(&nodeCache[(threadIdx.x + 1) % blockDim.x].x);
        __syncthreads();
        nodeCache[threadIdx.x] = treeNodes[nextNodeIndex + 1]; // Out-of-bounds read here
    }

    // Write result to global memory
    float4 nearestPoint = treeNodes[nearestIndex];
    queryPoints[idx * 3] = nearestPoint.x;
    queryPoints[idx * 3 + 1] = nearestPoint.y;
    queryPoints[idx * 3 + 2] = nearestPoint.z;
}
