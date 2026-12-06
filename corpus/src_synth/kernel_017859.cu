// task: Check collision for multiple robot configurations simultaneously (float, batched AABB).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   numRobots: int - number of robots to check collisions for
//         aabbMinBatch: float* - pointer to batch of min AABB coordinates [x, y, z]
//         aabbMaxBatch: float* - pointer to batch of max AABB coordinates [x, y, z]
// bounds: numRobots must be a positive multiple of 32
// launch: grid size of (numRobots/32), block size of (32,1,1)
extern "C" __global__ void kernel_entry(int numRobots, float* aabbMinBatch, float* aabbMaxBatch) {
    int robotIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (robotIndex >= numRobots) return;

    int baseIndex = robotIndex * 6; // Each robot has 6 values in the batch
    float minAABBx = aabbMinBatch[baseIndex];
    float minAABBy = aabbMinBatch[baseIndex + 1];
    float minAABBz = aabbMinBatch[baseIndex + 2];
    float maxAABBx = aabbMaxBatch[baseIndex + 3];
    float maxAABBy = aabbMaxBatch[baseIndex + 4];
    float maxAABBz = aabbMaxBatch[baseIndex + 5];

    // Bounds check for the current robot's AABB
    if (minAABBx < 0 || minAABBy < 0 || minAABBz < 0 ||
        maxAABBx > 1 || maxAABBy > 1 || maxAABBz > 1) {
        // Introduce a write-after-write race by removing the conditional guard
        aabbMinBatch[baseIndex] = -1; // This will cause a WAW race
    }
}
