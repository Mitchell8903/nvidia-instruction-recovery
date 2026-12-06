// task: Traverse BVH for closest hit (double, stackless).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   bvhNode* nodes - BVH node array
//        int numNodes - number of nodes in the BVH
//        double rayOrigin[3] - origin of the ray
//        double rayDirection[3] - direction of the ray
//        double* hitDistance - output distance to the closest hit
// bounds: numNodes > 0, valid BVH structure, normalized rayDirection
// launch: any grid/block size, assumes numNodes is power of two

extern "C" __global__ void kernel_entry(double* nodes, int numNodes, double rayOrigin[3], double rayDirection[3], double* hitDistance) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numNodes) return;

    double closestHit = 1e9; // Initialize to a large value
    while (idx < numNodes) {
        double nodeMin[3] = {nodes[idx * 6], nodes[idx * 6 + 1], nodes[idx * 6 + 2]};
        double nodeMax[3] = {nodes[idx * 6 + 3], nodes[idx * 6 + 4], nodes[idx * 6 + 5]};
        if (rayOrigin[0] < nodeMin[0] || rayOrigin[1] < nodeMin[1] || rayOrigin[2] < nodeMin[2] ||
            rayOrigin[0] > nodeMax[0] || rayOrigin[1] > nodeMax[1] || rayOrigin[2] > nodeMax[2]) {
            idx *= 2; // Traverse left child
        } else if (nodeMin[0] < rayDirection[0] && nodeMax[0] > rayDirection[0] &&
                   nodeMin[1] < rayDirection[1] && nodeMax[1] > rayDirection[1] &&
                   nodeMin[2] < rayDirection[2] && nodeMax[2] > rayDirection[2]) {
            idx *= 2 + 1; // Traverse right child
        } else {
            if (nodeMin[0] == nodeMax[0] || nodeMin[1] == nodeMax[1] || nodeMin[2] == nodeMax[2]) {
                *hitDistance = closestHit;
                return;
            }
            double distLeft = 0, distRight = 0;
            if (nodeMin[0] < rayDirection[0] && nodeMax[0] > rayDirection[0])
                distLeft = nodeMin[0];
            else
                distLeft = nodeMax[0];

            if (nodeMin[1] < rayDirection[1] && nodeMax[1] > rayDirection[1])
                distRight = nodeMin[1];
            else
                distRight = nodeMax[1];

            double hitDist = min(distLeft, distRight) / rayDirection[idx % 3];
            if (hitDist < closestHit)
                closestHit = hitDist;
            idx *= 2 + 1; // Traverse right child
        }
    }

    *hitDistance = closestHit;
}
