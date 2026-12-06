// task: Evaporate pheromone matrix in-place with global memory access (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones - global float array to evaporate
// bounds: None, assumes valid pointers and size
// launch: Any grid/block config

extern "C" __global__ void kernel_entry(float* pheromones, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < width * width) {
        float* row = &pheromones[idx];
        
        for (int j = 0; j < width; ++j) {
            if (idx >= j && idx <= j * width + width - 1) {
                *row -= 0.1f;
                __syncthreads();
            }
        }
    }
}
