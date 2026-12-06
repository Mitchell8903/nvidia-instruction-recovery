// task: Seed extension with X-drop heuristic (int, DNA, fixed drop value)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* seeds, // input seeds
    char* dna,  // DNA sequence
    const int drop_value, // fixed drop value
    const int seq_len, // length of the DNA sequence
    const int num_seeds) // number of seeds to process
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_seeds) return;

    const int seed_pos = seeds[tid];
    if (seed_pos < 0 || seed_pos >= seq_len) return;

    for (int i = seed_pos; i < seq_len; ++i)
    {
        if (dna[i] == 'N') break;
        dna[i] -= drop_value; // Removed atomicAdd
        if (dna[i] < 'A') dna[i] += 26; // wrap around if below 'A'
    }
}
