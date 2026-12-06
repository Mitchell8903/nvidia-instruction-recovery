// task: Evaluate float fitness for slime mould positions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *positions - pointer to the positions of slime mould cells, 
//         int numCells - number of slime mould cells,
//         float *fitness - pointer to store fitness values for each cell,
//         float attractionFactor - factor affecting the attraction between cells,
//         float repulsionFactor - factor affecting the repulsion between cells
// bounds: numCells >= 1
// launch: grid-stride loop, block size = any positive integer

__device__ float calculateFitness(float *positions, int index, int numCells, float attractionFactor, float repulsionFactor) {
    float fitness = 0.0f;
    for (int i = 0; i < numCells; ++i) {
        if (i != index) {
            long long dx = (long long)(positions[index * 2 + 0] - positions[i * 2 + 0]);
            long long dy = (long long)(positions[index * 2 + 1] - positions[i * 2 + 1]);
            float distanceSquared = dx * dx + dy * dy;
            if (distanceSquared > 0) {
                fitness += attractionFactor / distanceSquared;
                fitness -= repulsionFactor * (float)sqrt(distanceSquared);
            }
        }
    }
    return fitness;
}

extern "C" __global__ void kernel_entry(float *positions, int numCells, float *fitness, float attractionFactor, float repulsionFactor) {
    if (blockIdx.x * blockDim.x + threadIdx.x < numCells) {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        fitness[index] = calculateFitness(positions, index, numCells, attractionFactor, repulsionFactor);
    }
}
