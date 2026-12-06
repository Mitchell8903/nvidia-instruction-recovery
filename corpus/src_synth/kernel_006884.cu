// task: Generate cell list for neighbor search (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   positions (float*), numParticles (int), cellSize (float), cellList (int**), offsets (int*)
// bounds: positions is a valid pointer to at least numParticles * 3 floats, cellList and offsets are valid pointers for output
// launch: grid stride loop over particles

extern "C" __global__ void kernel_entry(float* positions, int numParticles, float cellSize, int** cellList, int* offsets) {
    const int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particleIndex >= numParticles) return;

    float3 pos = {positions[particleIndex * 3], positions[particleIndex * 3 + 1], positions[particleIndex * 3 + 2]};
    int cellX = static_cast<int>(pos.x / cellSize);
    int cellY = static_cast<int>(pos.y / cellSize);
    int cellZ = static_cast<int>(pos.z / cellSize);

    // Ensure cells are within bounds
    cellX = max(0, min(cellX, gridDim.x - 1));
    cellY = max(0, min(cellY, gridDim.y - 1));
    cellZ = max(0, min(cellZ, gridDim.z - 1));

    int cellIndex = cellX + cellY * gridDim.x + cellZ * gridDim.x * gridDim.y;
    atomicAdd(&offsets[cellIndex], 1);

    // Missing __syncthreads() here
}
