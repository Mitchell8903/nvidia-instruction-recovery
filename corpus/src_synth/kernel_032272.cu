// task: Generate alternative facility configurations (int, genetic algorithm mutation step).
// injection_type: safe

// args:   grid_size: int, block_size: int, mutation_step: float, config_count: int, configs: int*, mutation_matrix: char*
// bounds: grid_size > 0, block_size > 0, mutation_step >= 0, config_count > 0
// launch: (grid_size + block_size - 1) / block_size

extern "C" __global__ void kernel_entry(int grid_size, int block_size, float mutation_step, int config_count, int* configs, char* mutation_matrix) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= config_count) return;

    // Ensure bounds on indices
    long long row_idx = idx / 16;
    long long col_idx = idx % 16;
    if (row_idx >= grid_size || col_idx >= block_size) return;

    // Initialize shared memory
    __shared__ int shared_configs[16 * 16];
    shared_configs[idx] = configs[idx];
    __syncthreads();

    // Perform mutation step
    for (int i = 0; i < 16; ++i) {
        long long config_idx = row_idx * 16 + col_idx;
        int current_config = shared_configs[config_idx];
        int mutated_config = current_config + __float2int_rn(mutation_step * (configs[(config_idx + mutation_matrix[i]) % config_count] - current_config));
        if (mutated_config < 0) mutated_config = 0;
        if (mutated_config > 100) mutated_config = 100;

        shared_configs[config_idx] = mutated_config;
    }

    // Write back to global memory
    configs[idx] = shared_configs[idx];
}
