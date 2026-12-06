// task: Use `atomicCAS` to update a shared `unsigned int` RNG seed for a block-wide random stream
// injection_type: war_data_race

// args:   seed_ptr - pointer to the shared seed; out_val - output value
// bounds: seed_ptr points to valid shared memory in the block, size is sufficient for block size
// launch: blockIdx.x must be 0, blockDim.x equals gridDim.x

extern "C" __global__ void kernel_entry(unsigned int* seed_ptr, unsigned int* out_val) {
    unsigned int old_seed = *seed_ptr;
    unsigned int new_seed;

    do {
        new_seed = (old_seed * 1103515245 + 12345) % 4294967296;
    } while (!atomicCAS(seed_ptr, old_seed, new_seed) == old_seed);

    // Removed __syncthreads() to introduce WAR race
    int tid = threadIdx.x;
    *out_val = new_seed * (tid + 1);
}
