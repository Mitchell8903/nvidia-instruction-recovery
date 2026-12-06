// task: Initialize per-thread XOR-shift random number generator states (unsigned int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int* seed_states) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    // XOR-shift random number generator initialization state
    unsigned int seed = tid ^ (tid << 13);
    seed ^= seed >> 7;
    seed ^= seed << 17;
    
    // WAW race: Remove the if guard to allow multiple threads to write to the same address
    seed_states[0] = seed; // Multiple threads will unconditionally write to this location
}
