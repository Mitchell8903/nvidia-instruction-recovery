// task: Initialize pheromone trails for ACO on a graph (float, uniform).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pheromones - output array of pheromone values (float*)
// bounds: pheromones is at least size num_nodes * num_nodes
// launch: grid-stride loop over all nodes
extern "C" __global__ void kernel_entry(float* pheromones, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes * num_nodes) return;

    pheromones[idx] = 1.0f; // initialize pheromone value to uniform 1.0
}
