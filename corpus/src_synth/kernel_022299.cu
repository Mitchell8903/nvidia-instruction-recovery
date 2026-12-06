// task: Replacement strategy: Steady-state replacement, replacing one worst individual.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculateDistance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* populationX, float* populationY, float* fitness, int popSize, int bestIndex) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < popSize && idx != static_cast<long long>(bestIndex)) {
        float dist = calculateDistance(populationX[idx], populationY[idx], populationX[bestIndex], populationY[bestIndex]);
        if (dist > 0.5f) { // Steady-state replacement threshold
            fitness[idx] = -1; // Mark for replacement
        }
    }
}
