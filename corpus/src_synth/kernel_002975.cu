// task: Traverse BVH using a fixed-size per-thread stack (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   bvhNodes - pointer to BVH nodes, nNodes - number of BVH nodes, queryPos - position of the query point
// bounds: nNodes > 0, valid BVH structure
// launch: grid-stride loop, single block with threads equal to or greater than the depth of the BVH

extern "C" __global__ void kernel_entry(float* bvhNodes, int nNodes, float3 queryPos) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nNodes) return;

    int stack[16];
    int top = -1;

    stack[++top] = tid; // Start with the root node

    while (top >= 0) {
        int nodeId = stack[top--];

        // Assuming each BVH node has a structure: [minX, minY, minZ, maxX, maxY, maxZ]
        float3 minBounds = make_float3(bvhNodes[nodeId * 6 + 0], bvhNodes[nodeId * 6 + 1], bvhNodes[nodeId * 6 + 2]);
        float3 maxBounds = make_float3(bvhNodes[nodeId * 6 + 3], bvhNodes[nodeId * 6 + 4], bvhNodes[nodeId * 6 + 5]);

        if (queryPos.x < minBounds.x || queryPos.x > maxBounds.x ||
            queryPos.y < minBounds.y || queryPos.y > maxBounds.y ||
            queryPos.z < minBounds.z || queryPos.z > maxBounds.z) {
            continue; // Query point is outside the node's bounds
        }

        int leftChild = bvhNodes[nodeId * 6 + 6];
        int rightChild = bvhNodes[nodeId * 6 + 7];

        if (leftChild >= 0 && rightChild >= 0) {
            stack[++top] = leftChild;
            stack[++top] = rightChild; // Process children in reverse order
        } else {
            // Node is a leaf node, perform intersection test with the object here
            // For simplicity, we assume the object ID is stored in the left child field of the leaf node
            int objectId = leftChild;
            // Perform intersection test with objectId and queryPos
            // If intersected, store or process the result
        }
    }
}
