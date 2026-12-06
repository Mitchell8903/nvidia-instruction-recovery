// task: Compute `int` unique grid cell IDs for `double` precision particle coordinates
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles - input array of particle coordinates (x, y)
// bounds: particles is a 2D array with dimensions [numParticles][2] where numParticles > 0
// launch: gridDim.x = ceil(numParticles / blockDim.x), blockDim.x >= 1

extern "C" __global__ void kernel_entry(double* particles, int* cellIDs, int numParticles, double cellSize) {
    long long particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex < numParticles) {
        // Ensure bounds are within valid range (assuming non-negative coordinates)
        if (particles[particleIndex * 2] >= 0 && particles[particleIndex * 2 + 1] >= 0 &&
            particles[particleIndex * 2] / cellSize < static_cast<double>(numParticles) &&
            particles[particleIndex * 2 + 1] / cellSize < static_cast<double>(numParticles)) {
            int cellIDX = static_cast<int>(particles[particleIndex * 2] / cellSize);
            int cellIDY = static_cast<int>(particles[particleIndex * 2 + 1] / cellSize);

            cellIDs[particleIndex] = cellIDX * numParticles + cellIDY;
        } else {
            cellIDs[particleIndex] = -1; // Out of bounds
        }
    }
}
