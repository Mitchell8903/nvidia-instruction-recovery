// task: Perform multi-objective mutation, considering multiple fitness functions for mutation outcome.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pop_size (population size), num_objs (number of objectives),
//        parent_idx (parent index in population), offspring_ptr (pointer to offspring data)
// bounds: pop_size > 0, num_objs > 0, parent_idx < pop_size
// launch: grid-stride loop over all individuals, each thread handles one individual

extern "C" __global__ void kernel_entry(int pop_size, int num_objs, int parent_idx, float* offspring_ptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    // Example mutation logic for simplicity
    for (int i = 0; i <= num_objs; ++i) { // out-of-bounds write: change '<' to '<='
        long long global_idx = static_cast<long long>(parent_idx) * num_objs + i;
        float& offspring_val = offspring_ptr[global_idx];
        offspring_val += __sinf(offspring_val) * 0.1f; // Example mutation operation
    }
}
