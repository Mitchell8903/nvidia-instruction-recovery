// task: Replacement strategy: Age-based replacement, removing oldest individuals.
// injection_type: war_data_race

// args:   population[long long]: Array of ages
// bounds: population_size > 0, indices are within bounds
// launch: grid-stride loop, block size < population_size

extern "C" __global__ void kernel_entry(long long* population, int population_size) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= population_size) {
        return;
    }

    long long local_age = population[blockIdx.x * blockDim.x + threadIdx.x];
    long long oldest = local_age;

    // Find the oldest individual in the block
    for (int i = 1; i < blockDim.x; ++i) {
        if ((blockIdx.x * blockDim.x + threadIdx.x + i) < population_size) {
            if (population[blockIdx.x * blockDim.x + threadIdx.x + i] > oldest) {
                oldest = population[blockIdx.x * blockDim.x + threadIdx.x + i];
            }
        }
    }

    // Replace the youngest individual with the oldest in the block
    __shared__ long long shared_ages[256];
    shared_ages[threadIdx.x] = local_age;

    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            if (shared_ages[i] > oldest) {
                shared_ages[0] = shared_ages[i];
                break;
            }
        }
        population[blockIdx.x * blockDim.x + threadIdx.x] = shared_ages[0];
    }

    // Remove the synchronization barrier to introduce a WAR race
}
