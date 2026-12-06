// task: Traverse BVH for closest hit using 64-bit node pointers (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   bvhNodes: Pointer to the BVH nodes, queryPoints: Pointer to query points, results: Pointer to store results
// bounds: bvhNodes: Node pointers, queryPoints: 3D points, results: Indexes of closest hits
// launch: Grid-stride loop over all query points, each thread processes one point

__device__ int findClosestHit(double* nodePointers, double* queryPoint, double maxDist) {
    int hitIndex = -1;
    double minDist = maxDist;

    for (int i = 0; i < 3; ++i) { // Iterate over each dimension
        if (queryPoint[i] >= nodePointers[0]) {
            if (queryPoint[i] <= nodePointers[1]) continue; // Point is within current node's bounds, no need to traverse further
            int leftChild = *reinterpret_cast<int*>(&nodePointers[2]); // Left child pointer
            hitIndex = findClosestHit(nodePointers + leftChild, queryPoint, minDist);
        } else {
            int rightChild = *reinterpret_cast<int*>(&nodePointers[6]); // Right child pointer
            hitIndex = findClosestHit(nodePointers + rightChild, queryPoint, minDist);
        }
        if (hitIndex != -1) return hitIndex; // Early exit if a closer hit is found
    }

    double currentDist = *reinterpret_cast<double*>(&nodePointers[3]); // Distance to current node's center
    if (currentDist < minDist) {
        minDist = currentDist;
        hitIndex = *reinterpret_cast<int*>(&nodePointers[4]); // Index of closest hit in this node
    }

    return hitIndex;
}

extern "C" __global__ void kernel_entry(double* bvhNodes, double* queryPoints, int* results, int numQueryPoints, double maxDist) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numQueryPoints) {
        double* queryPoint = queryPoints + idx * 3; // Each point is a triplet
        results[idx] = findClosestHit(bvhNodes, queryPoint, maxDist);
    }
}
