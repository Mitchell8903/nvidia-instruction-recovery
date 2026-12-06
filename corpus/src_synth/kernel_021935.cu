// task: Initialize float population using values from a pre-defined grid.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* population, const float* grid_data, int population_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < population_size) {
        // Injected WAW data race: remove atomicity and the guard
        population[idx] = idx;  // Non-atomic write
    }
}
