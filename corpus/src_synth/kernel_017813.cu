// task: Update costs for multi-objective path planning (weighted sum, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   costMap: pointer to the grid of cost values (float*), width: width of the cost map (int), height: height of the cost map (int), weights: pointer to weight factors (float*), numWeights: number of objectives (int), newCosts: pointer to store updated costs (float*)
// bounds: costMap is a 2D grid with dimensions width x height, weights array has at least numWeights elements
// launch: grid size is ((width + blockDim.x - 1) / blockDim.x) * ((height + blockDim.y - 1) / blockDim.y), block size can be up to 32x32

extern "C" __global__ void kernel_entry(float* costMap, int width, int height, float* weights, int numWeights, float* newCosts) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;

    float totalCost = 0.0f;
    for (int i = 0; i < numWeights; ++i) {
        totalCost += costMap[index] * weights[i];
    }

    newCosts[index] = totalCost; // Removed __syncthreads() here
}
