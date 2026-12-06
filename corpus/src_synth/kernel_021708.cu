// task: Perform mutation for half precision individuals with clamped values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mutations: pointer to array of mutations, each mutation is a pair of (index, value)
// bounds: mutations are within valid indices, values are within [0, 1]
// launch: each thread processes one mutation

__device__ __forceinline__
float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(const float* mutations, float* population, int num_mutations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_mutations) {
        long long mutation_index = static_cast<long long>(mutations[idx * 2]);
        if (mutation_index >= 0 && mutation_index < gridDim.x * blockDim.x) {
            float new_value = clamp(population[mutation_index] + mutations[idx * 2 + 1]);
            // Removed __syncthreads()
            population[mutation_index] = new_value;
        }
    }
}
