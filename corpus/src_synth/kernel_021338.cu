// task: Deposit float pheromone for local search within an ant's path
// injection_type: oob_read

// args:   [0] pheromones: pointer to shared array of pheromone values
// bounds: 1 <= num_ants <= blockDim.x
// launch: Each thread updates one pheromone value based on its index

extern "C" __global__ void kernel_entry(float* pheromones, int num_ants) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_ants) {
        // Example update: increase pheromone by 1.0
        pheromones[idx + 1] += 1.0f;  // OOB read injection
        __syncthreads();
    }
}
