// task: Generate a set of random amino acid sequences with specified length (char, PRNG)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int length, unsigned seed) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length) return;

    // Initialize PRNG state
    unsigned rand_state = seed + static_cast<unsigned>(index);
    
    // Generate random amino acid sequence
    char aa;
    do {
        aa = 'A' + __umul24(rand_state, 20) % 20; // 20 amino acids
        rand_state *= 1664525;
        rand_state += 1013904223;
    } while (aa == 'X'); // Ensure no padding characters

    output[index] = aa; // Vulnerable: non-atomic write without guard
}
