// task: Batch IK solver for N 6-DOF arms, prioritizing position error over orientation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* orientations, float* targets, float* errors, int numArms) {
    const int armIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (armIdx >= numArms) {
        return;
    }
    
    float targetX = targets[armIdx * 3];
    float targetY = targets[armIdx * 3 + 1];
    float targetZ = targets[armIdx * 3 + 2];
    
    float currentX = positions[armIdx * 3];
    float currentY = positions[armIdx * 3 + 1];
    float currentZ = positions[armIdx * 3 + 2];
    
    float errorX = targetX - currentX;
    float errorY = targetY - currentY;
    float errorZ = targetZ - currentZ;
    
    float positionError = errorX * errorX + errorY * errorY + errorZ * errorZ;
    
    errors[armIdx + 1] = positionError; // OOB WRITE
}
