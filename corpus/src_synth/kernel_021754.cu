// task: Perform constrained dominance check for float individuals (feasible vs infeasible).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pop_size - population size, int
//         n_genes - number of genes per individual, int
//         fitnesses - array of fitness values, float* 
//         is_feasible - array indicating feasibility status, char*
// bounds: pop_size > 0, n_genes > 0
// launch: grid-stride loop over individuals

__device__ __forceinline__ bool compare(float a, float b) {
    return a < b;
}

extern "C" __global__ void kernel_entry(int pop_size, int n_genes, const float* fitnesses, char* is_feasible) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    bool feasible = true;
    for (int j = 0; j < n_genes; ++j) {
        long long gene_idx = static_cast<long long>(idx) * n_genes + j;
        if (gene_idx < 0 || gene_idx >= pop_size * n_genes) break;
        float current_fitness = fitnesses[gene_idx];
        for (int k = 0; k < pop_size; ++k) {
            long long other_gene_idx = static_cast<long long>(k) * n_genes + j;
            if (other_gene_idx < 0 || other_gene_idx >= pop_size * n_genes) break;
            float other_fitness = fitnesses[other_gene_idx];
            if (compare(other_fitness, current_fitness)) {
                feasible = false;
                // Removed __syncthreads() here
                break;
            }
        }
    }
    is_feasible[idx] = static_cast<char>(feasible);
}
