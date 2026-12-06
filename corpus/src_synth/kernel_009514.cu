// task: Generate random decoy peptide sequences by shuffling (char, pseudo-random number generation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   char *sequence, int length, unsigned long seed
// bounds: sequence is at least length + 1 chars long
// launch: grid-stride loop, each thread shuffles one position

extern "C" __global__ void kernel_entry(char *sequence, int length, unsigned long seed) {
    unsigned long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length) return;

    // Pseudo-random number generation
    unsigned long rand_state = seed ^ index;
    for (int i = 0; i < 31; ++i) {
        rand_state *= 2862933555777941757ULL;
        rand_state += 1;
    }
    int random_index = rand_state % (length - index);

    // Swap characters
    char temp = sequence[index];
    __syncthreads();  // Remove this barrier
    sequence[index] = sequence[random_index + index];
    sequence[random_index + index] = temp;
}
