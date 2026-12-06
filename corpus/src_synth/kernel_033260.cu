// task: Generate 16-byte random salt for a KDF using a PRNG (thread-local state)
// injection_type: waw_data_race

// args:   seed: unsigned int, initial seed value
// bounds: none
// launch: one thread per block

extern "C" __global__ void kernel_entry(unsigned int *salt, unsigned int seed) {
    // Generate a 16-byte random salt using a PRNG with thread-local state
    const int tid = threadIdx.x;
    unsigned int local_seed = seed ^ (tid << 2);
    
    for (int i = 0; i < 4; ++i) {
        // WAW data race: multiple threads write to the same memory address without coordination
        salt[0] = __umulhi(local_seed, 1664525u) + 1013904223u;
        local_seed = salt[0];
    }
}
