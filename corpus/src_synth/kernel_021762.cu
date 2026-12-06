// task: Select individuals from a multi-objective population using epsilon-dominance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   population: input device array of float4 representing individuals (x, y, z, value)
//         n_individuals: number of individuals in the population (int)
//         epsilon: epsilon value for dominance (float)
// bounds: population is at least 1 individual; epsilon > 0
// launch: grid-stride loop over individuals

__device__ bool is_dominated(float4 a, float4 b, float epsilon) {
    return (a.x <= b.x + epsilon && a.y <= b.y + epsilon && a.z <= b.z + epsilon);
}

extern "C" __global__ void kernel_entry(float4* population, int n_individuals, float epsilon) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_individuals) return;

    bool is_dominated_by_any = false;
    for (int j = 0; j < n_individuals; ++j) {
        if (j == i) continue;
        if (is_dominated(population[j], population[i], epsilon)) {
            is_dominated_by_any = true;
            break;
        }
    }

    // Shared memory to store dominance status
    __shared__ bool shared_is_dominated[32];
    int tid = threadIdx.x % 32;
    shared_is_dominated[tid] = is_dominated_by_any;
    __syncthreads();

    if (tid == 0) {
        bool all = true;
        for (int k = 1; k < blockDim.x / 32; ++k) {
            all &= shared_is_dominated[k * 32];
        }
        if (!all) return;

        // Mark the individual as not dominated
        population[i].w = -1.0f; // Non-atomic write instead of atomic operation
    }

    __syncthreads();
}
