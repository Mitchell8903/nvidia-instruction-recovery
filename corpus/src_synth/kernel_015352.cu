// task: Update `double` chemical abundances using precomputed reaction rates.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_abundances: pointer to double precision array of chemical abundances
// bounds: gridDim.x = number of elements in d_abundances, blockDim.x = 1
// launch: 1D kernel with gridDim.x blocks and 1 thread per block

__device__ void update_abundance(double *d_abundances, const double *d_reaction_rates, int element_index) {
    long long idx = (long long)blockIdx.x;
    if (idx >= gridDim.x) return;

    __shared__ double shared_rate;
    // Removed the guard to allow multiple threads to write
    shared_rate = d_reaction_rates[element_index];
    __syncthreads();

    // Introduced a WAW race by removing atomicity and the guard
    d_abundances[idx] += shared_rate * d_abundances[idx];
}

extern "C" __global__ void kernel_entry(double *d_abundances, const double *d_reaction_rates, int num_elements) {
    for (int i = blockIdx.x; i < num_elements; i += gridDim.x) {
        update_abundance(d_abundances, d_reaction_rates, i);
    }
}
