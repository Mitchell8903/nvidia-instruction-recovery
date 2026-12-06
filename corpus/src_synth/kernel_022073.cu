// task: Calculate Hamming distance fitness for bitstring (int array) chromosomes.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_chromosomes: input bitstrings, d_distances: output distances, n_chromosomes: number of chromosomes, chromosome_size: size of each chromosome in bits
// bounds: n_chromosomes > 0, chromosome_size > 0
// launch: one block per chromosome, threads_per_block = chromosome_size

extern "C" __global__ void kernel_entry(int* d_chromosomes, int* d_distances, int n_chromosomes, int chromosome_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chromosome_size * n_chromosomes) return;

    long long global_idx = static_cast<long long>(blockIdx.x) * chromosome_size + threadIdx.x;
    int distance = 0;

    for (int i = 1; i < n_chromosomes; ++i) {
        int other_idx = (global_idx / chromosome_size + i) % n_chromosomes;
        for (int j = 0; j < chromosome_size; ++j) {
            if ((d_chromosomes[global_idx / sizeof(int)] & (1 << (global_idx % sizeof(int)))) != 
                (d_chromosomes[other_idx / sizeof(int)] & (1 << (other_idx % sizeof(int))))) {
                distance++;
            }
        }
    }

    // WAW race: replace atomicAdd with a plain non-atomic write
    d_distances[idx] = distance;  // Removed the atomic operation
}
