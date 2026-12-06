// task: Apply uniform crossover for int8 binary population (bit-level).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int8_t* __restrict__ parent1,
    int8_t* __restrict__ parent2,
    int8_t* __restrict__ child,
    unsigned int population_size,
    unsigned int individual_size
) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= population_size) return;

    for (unsigned int i = 0; i <= individual_size; ++i) { // Modify the loop to go one past the end
        const unsigned long long global_idx = static_cast<unsigned long long>(idx) * individual_size + i;
        child[global_idx] = __popc(parent1[global_idx]) > __popc(parent2[global_idx]) ? parent1[global_idx] : parent2[global_idx];
    }
}
