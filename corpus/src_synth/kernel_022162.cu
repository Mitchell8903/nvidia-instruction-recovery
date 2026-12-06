// task: Select parents by dividing population into sub-populations and picking best from each.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pop - population data (float*), size - population size (int), parent_size - number of parents to select (int), output - selected parents (float*)
// bounds: pop is a valid pointer, size > 0, parent_size <= size
// launch: gridDim.x * blockDim.x >= parent_size

extern "C" __global__ void kernel_entry(float* pop, int size, int parent_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < parent_size) {
        int sub_pop_size = size / gridDim.x;
        int start_idx = sub_pop_size * blockIdx.x;
        
        // Initialize best index and value
        int best_idx = 0;
        float best_value = pop[start_idx];
        
        // Iterate over the current sub-population to find the best individual
        for (int i = 1; i < sub_pop_size; ++i) {
            float current_value = pop[start_idx + i];
            if (current_value > best_value) {
                best_value = current_value;
                best_idx = i;
            }
        }
        
        // Write the best individual to the output
        output[idx] = pop[start_idx + best_idx];  // OOB WRITE HERE: pop[start_idx + best_idx]
    }
}
