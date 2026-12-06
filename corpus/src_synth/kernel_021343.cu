// task: Pheromone trail update for ant system (AS) with global pheromone deposit
// injection_type: war_data_race

// args:   pheromone_grid: float pointer to shared pheromone grid, ants: int number of ants, pheromone_deposit_rate: float rate at which pheromones are deposited
// bounds: None
// launch: (threads_per_block, blocks_per_grid) where threads_per_block should be a multiple of 32 and blocks_per_grid should be a multiple of the number of ants

extern "C" __global__ void kernel_entry(float* pheromone_grid, int ants, float pheromone_deposit_rate) {
    extern __shared__ float shared_pheromones[];

    // Initialize local index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= ants) return; // Bounds check

    // Load initial pheromone value from global memory to shared memory
    int grid_idx = static_cast<int>(idx / 32); // Assuming a 32x32 grid for simplicity
    shared_pheromones[threadIdx.x] = pheromone_grid[grid_idx];

    __syncthreads(); // Ensure all threads have read the pheromone value

    // Update pheromone value in shared memory
    shared_pheromones[threadIdx.x] += pheromone_deposit_rate;

    // Write updated pheromone value back to global memory
    pheromone_grid[grid_idx] = shared_pheromones[threadIdx.x]; // Removed the second __syncthreads()
}
