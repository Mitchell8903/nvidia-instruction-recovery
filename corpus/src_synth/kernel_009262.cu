// task: Generate random DNA sequences using a PRNG per thread.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int sequence_length, unsigned long long seed) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    unsigned long long local_seed = seed ^ tid;
    for (int i = 0; i < sequence_length; ++i) {
        // Generate a random number between 0 and 3
        unsigned int rand_num = __popcll(local_seed);
        local_seed *= 1103515245 + 12345;
        output[tid * sequence_length + i] = "ATCG"[rand_num % 4];
    }
}
