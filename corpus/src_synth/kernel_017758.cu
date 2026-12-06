// task: Check OBB-OBB collision for multiple pairs (float, separating axis theorem).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   boxes1 - array of first set of AABBs, boxes2 - array of second set of AABBs,
//         num_boxes - number of AABB pairs to check, results - output array for collision results
// bounds: each AABB is defined by 6 floats (minX, minY, minZ, maxX, maxY, maxZ)
// launch: 1 block per pair, grid size equal to the number of pairs

extern "C" __global__ void kernel_entry(float* boxes1, float* boxes2, int num_boxes, char* results) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_boxes) return;

    // Unpack AABBs
    float minX1 = boxes1[index * 6];
    float minY1 = boxes1[index * 6 + 1];
    float minZ1 = boxes1[index * 6 + 2];
    float maxX1 = boxes1[index * 6 + 3];
    float maxY1 = boxes1[index * 6 + 4];
    float maxZ1 = boxes1[index * 6 + 5];

    float minX2 = boxes2[index * 6];
    float minY2 = boxes2[index * 6 + 1];
    float minZ2 = boxes2[index * 6 + 2];
    float maxX2 = boxes2[index * 6 + 3];
    float maxY2 = boxes2[index * 6 + 4];
    float maxZ2 = boxes2[index * 6 + 5];

    // Separating axis theorem
    if (maxX1 < minX2 || minX1 > maxX2 ||
        maxY1 < minY2 || minY1 > maxY2 ||
        maxZ1 < minZ2 || minZ1 > maxZ2) {
        results[index] = 0; // No collision
    } else {
        results[index + 1] = 1; // Collision (out-of-bounds write)
    }
}
