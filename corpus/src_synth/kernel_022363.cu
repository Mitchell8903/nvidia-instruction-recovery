// task: MMAS pheromone update: initialize pheromone to tau_max (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromones, float tau_max, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    if (idx <= N) pheromones[idx] = tau_max;  // Vulnerable line
}
