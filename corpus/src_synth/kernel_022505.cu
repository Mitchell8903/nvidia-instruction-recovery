// task: Apply a custom non-linear pheromone decay function (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* pheromones - input/output pheromone values
// bounds: Each thread processes one element in pheromones.
// launch: pheromones must be allocated and accessible to all threads.

extern "C" __global__ void kernel_entry(float* pheromones) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float& p = pheromones[idx + 1]; // Shift read index by +1
    // Custom non-linear pheromone decay function
    p = 1.0f - exp(-p);
}
