// task: Update 2D Lenia next state for `float` cells, with a gradient-based rule adjustment.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float applyGradient(float cellValue, float laplacian) {
    return cellValue + (cellValue * laplacian);
}

extern "C" __global__ void kernel_entry(
    const float* inCells, 
    float* outCells, 
    int2 gridSize, 
    float diffusionRate, 
    float growthFactor, 
    float laplacian
) {
    int2 pos = {blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y};
    
    if (pos.x < 0 || pos.x >= gridSize.x || pos.y < 0 || pos.y >= gridSize.y) return;
    
    long long index = static_cast<long long>(pos.y) * gridSize.x + pos.x;
    
    float currentValue = inCells[index];
    float nextValue = applyGradient(currentValue, laplacian);
    
    outCells[index] = currentValue * growthFactor + diffusionRate * nextValue; // OOB read here
}
