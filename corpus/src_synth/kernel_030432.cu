// task: PIC particle reflection from PEC boundary (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions: float pointer to particle positions, velocities: float pointer to particle velocities, boundaryNormal: float array for the boundary normal vector, boundaryPoint: float array for a point on the boundary, numParticles: int number of particles
// bounds: positions and velocities are at least numParticles elements long, boundaryNormal is 3 elements, boundaryPoint is 3 elements, numParticles > 0
// launch: gridDim.x * blockDim.x >= numParticles

extern "C" __global__ void kernel_entry(float* positions, float* velocities, const float* boundaryNormal, const float* boundaryPoint, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        float px = positions[3 * idx];
        float py = positions[3 * idx + 1];
        float pz = positions[3 * idx + 2];

        float nx = boundaryNormal[0];
        float ny = boundaryNormal[1];
        float nz = boundaryNormal[2];

        float dx = px - boundaryPoint[0];
        float dy = py - boundaryPoint[1];
        float dz = pz - boundaryPoint[2];

        __syncthreads(); // Add synchronization barrier

        float distance = dx * nx + dy * ny + dz * nz;

        if (distance < 0.0f) {
            float vnx = velocities[3 * idx];
            float vny = velocities[3 * idx + 1];
            float vnz = velocities[3 * idx + 2];

            __syncthreads(); // Add synchronization barrier

            float dotProduct = vnx * nx + vny * ny + vnz * nz;

            velocities[3 * idx] -= 2.0f * dotProduct * nx;
            velocities[3 * idx + 1] -= 2.0f * dotProduct * ny;
            velocities[3 * idx + 2] -= 2.0f * dotProduct * nz;
        }
    }
}
