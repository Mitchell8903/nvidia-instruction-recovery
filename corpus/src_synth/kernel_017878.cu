// task: Update 3D grid cell occupancy probabilities using Bayesian update (float, log-odds).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridProb: input/output grid of probabilities, float*
// bounds: grid is 1024x1024x1024
// launch: gridDim.x * blockDim.x = number of cells to update

__device__ __forceinline__ void updateProbability(float* gridProb, int x, int y, int z) {
    const float priorLogOdds = -logf(0.5f); // P(C) = 0.5
    const float logOddsIncrement = 1.0f; // likelihood increment

    long long idx = (long long)x * 1024 * 1024 + y * 1024 + z;
    
    // Bounds check removed
    // if (x >= 0 && x < 1024 && y >= 0 && y < 1024 && z >= 0 && z < 1024) {
        float currentLogOdds = gridProb[idx];
        float newLogOdds = currentLogOdds + logOddsIncrement;
        
        // Apply Bayesian update
        if (newLogOdds > 38.0f) { // log(256)
            newLogOdds = 38.0f; // Clamp to max value
        } else if (newLogOdds < -38.0f) { // log(1/256)
            newLogOdds = -38.0f; // Clamp to min value
        }
        
        gridProb[idx] = newLogOdds;
    // }
}

extern "C" __global__ void kernel_entry(float* gridProb, int numCells) {
    for (int cellIdx = blockIdx.x * blockDim.x + threadIdx.x; cellIdx < numCells; cellIdx += blockDim.x * gridDim.x) {
        // Convert linear index back to 3D coordinates
        int x = cellIdx / (1024 * 1024);
        int y = (cellIdx % (1024 * 1024)) / 1024;
        int z = cellIdx % 1024;
        
        updateProbability(gridProb, x, y, z);
    }
}
