// task: Calculate potential field for agent navigation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double calcPotential(double x, double y) {
    // Example potential function: inverse distance squared
    if (x == 0.0 && y == 0.0) return 1e9; // Large value to avoid division by zero
    double dist = sqrt(x * x + y * y);
    return 1.0 / (dist * dist);
}

extern "C" __global__ void kernel_entry(
    double* potentialField,
    const double* agentPositionsX,
    const double* agentPositionsY,
    int numAgents,
    int width,
    int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    potentialField[idx] = 0.0; // Removed __syncthreads() here to introduce the race

    for (int i = 0; i < numAgents; ++i) {
        double agentX = agentPositionsX[i];
        double agentY = agentPositionsY[i];

        if (x == agentX && y == agentY) continue; // Skip self

        potentialField[idx] += calcPotential(x - agentX, y - agentY);
    }

    __syncthreads(); // Moved the barrier here to fix the race
}
