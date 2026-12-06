// task: Update `double` neutral fraction using a simple recombination-ionization balance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* neutral_fraction, const double* recombination_rate, const double* ionization_rate, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_elements)) return;

    __shared__ double shared_recomb[256];
    __shared__ double shared_ionize[256];

    // Load data into shared memory
    shared_recomb[threadIdx.x] = recombination_rate[idx];
    shared_ionize[threadIdx.x] = ionization_rate[idx];

    // Compute neutral fraction using recombination and ionization rates
    double recomb = shared_recomb[threadIdx.x];
    double ionize = shared_ionize[threadIdx.x];
    double new_fraction = neutral_fraction[idx] * (1 - recomb + ionize);

    // Write back the updated neutral fraction without synchronization
    neutral_fraction[idx] = new_fraction;
}
