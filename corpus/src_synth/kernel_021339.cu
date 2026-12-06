// task: Evaporate and deposit float pheromone trails using texture memory for read-only trails
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   (float*)pheromone_trails, (char*)trail_map, (int)width, (int)height
// bounds: width > 0, height > 0, pheromone_trails and trail_map are valid pointers
// launch: grid-stride loop, block size must be 1D

extern "C" __global__ void kernel_entry(float* pheromone_trails, const char* trail_map, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * height) return;

    long long idx = x / width * width + x % width;
    float& pheromone = pheromone_trails[idx];

    char trail = trail_map[idx];
    __syncthreads(); // Remove this barrier
    if (trail == 1) {
        pheromone *= 0.9f; // evaporate
    } else if (trail == 2) {
        pheromone += 1.0f; // deposit
    }
}
