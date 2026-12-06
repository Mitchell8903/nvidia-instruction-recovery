// task: Apply collision response forces to particles hitting a static plane (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, int numParticles, float planeNormalX, float planeNormalY, float planeNormalZ, float planeDistance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) {
        return;
    }
    
    // Calculate the dot product of the particle position with the plane normal
    float distance = positions[idx * 3] * planeNormalX +
                     positions[idx * 3 + 1] * planeNormalY +
                     positions[idx * 3 + 2] * planeNormalZ - planeDistance;
    
    if (distance < 0) {
        // Calculate the reflection vector
        float dotProduct = velocities[idx * 3] * planeNormalX +
                           velocities[idx * 3 + 1] * planeNormalY +
                           velocities[idx * 3 + 2] * planeNormalZ;
        
        __syncthreads(); // Remove this to introduce a race

        float reflectionFactor = -2.0f * dotProduct / (planeNormalX * planeNormalX + planeNormalY * planeNormalY + planeNormalZ * planeNormalZ);
        
        // Update the velocity
        velocities[idx * 3] += reflectionFactor * planeNormalX;
        velocities[idx * 3 + 1] += reflectionFactor * planeNormalY;
        velocities[idx * 3 + 2] += reflectionFactor * planeNormalZ;
    }
}
