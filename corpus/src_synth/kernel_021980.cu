// task: Apply a custom selection strategy for int individuals based on age and fitness.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   individuals: pointer to array of individuals (int)
//         ages:      pointer to array of ages (int)
//         fitnesses: pointer to array of fitness scores (float)
//         num_individuals: total number of individuals (int)
// bounds: num_individuals > 0
// launch: grid-stride loop over all individuals

__device__ int select_individual(int* individuals, int* ages, float* fitnesses, int num_individuals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_individuals) return -1;

    // Assuming the first individual is always selected initially
    int selected_idx = 0;
    float max_fitness = fitnesses[selected_idx];

    for (int i = 1; i <= num_individuals; ++i) {  // Out-of-bounds write here
        if (fitnesses[i] > max_fitness || 
            (fitnesses[i] == max_fitness && ages[i] < ages[selected_idx])) {
            selected_idx = i;
            max_fitness = fitnesses[i];
        }
    }

    return selected_idx;
}

extern "C" __global__ void kernel_entry(int* individuals, int* ages, float* fitnesses, int num_individuals) {
    int selected_idx = select_individual(individuals, ages, fitnesses, num_individuals);
    if (selected_idx != -1) {
        // Perform selection operation here
        // For example: individuals[0] = individuals[selected_idx];
    }
}
