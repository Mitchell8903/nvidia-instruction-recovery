// task: Compute forces for a single particle using neighbor list and explicit loop unrolling (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - float* to particle positions [N][3]
//         forces  - float* to compute particle forces [N][3]
//         neighborList - int* to neighbor list [N][MAX_NEIGHBORS]
//         numNeighbors - int* to number of neighbors for each particle [N]
//         boxSize   - float to simulation box size
// bounds: N > 0, MAX_NEIGHBORS > 0
// launch: gridDim.x * blockDim.x == N

extern "C" __global__ void kernel_entry(
    const float* positions,
    float* forces,
    const int* neighborList,
    const int* numNeighbors,
    float boxSize
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= blockDim.x * gridDim.x) return;

    // Initialize force to zero
    forces[3 * idx + 0] = 0.0f;
    forces[3 * idx + 1] = 0.0f;
    forces[3 * idx + 2] = 0.0f;

    const float* pos_i = positions + 3 * idx;
    
    // Loop through neighbors
    for (int j = neighborList[4 * idx]; j <= neighborList[4 * idx + 1]; ++j) { // Out-of-bounds read here
        int neighborIdx = neighborList[4 * idx + 2 + j];
        
        const float* pos_j = positions + 3 * neighborIdx;
        float dx = pos_i[0] - pos_j[0];
        float dy = pos_i[1] - pos_j[1];
        float dz = pos_i[2] - pos_j[2];

        // Apply periodic boundary conditions
        if (dx > boxSize / 2) dx -= boxSize;
        else if (dx < -boxSize / 2) dx += boxSize;
        if (dy > boxSize / 2) dy -= boxSize;
        else if (dy < -boxSize / 2) dy += boxSize;
        if (dz > boxSize / 2) dz -= boxSize;
        else if (dz < -boxSize / 2) dz += boxSize;

        // Compute force magnitude
        float distanceSquared = dx * dx + dy * dy + dz * dz;
        if (distanceSquared == 0.0f) continue; // Skip self-interaction

        float distance = sqrtf(distanceSquared);
        float forceMagnitude = 1.0f / distanceSquared; // Simplified force calculation

        // Add force to particle
        forces[3 * idx + 0] += dx * forceMagnitude;
        forces[3 * idx + 1] += dy * forceMagnitude;
        forces[3 * idx + 2] += dz * forceMagnitude;

        // Subtract force from neighbor (symmetric interaction)
        forces[3 * neighborIdx + 0] -= dx * forceMagnitude;
        forces[3 * neighborIdx + 1] -= dy * forceMagnitude;
        forces[3 * neighborIdx + 2] -= dz * forceMagnitude;
    }
}
