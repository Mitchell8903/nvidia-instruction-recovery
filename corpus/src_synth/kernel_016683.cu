// task: Generate `int` random indices for selecting target entities from a `global array` using `XORoshiro64*`.
// injection_type: raw_data_race

// args:   global_array: pointer to an array of integers; num_elements: number of elements in the array; num_indices: number of indices to generate; seed1, seed2: seeds for XORoshiro64* PRNG; output_indices: pointer to store generated indices
// bounds: num_elements > 0, num_indices <= num_elements
// launch: gridDim.x * blockDim.x >= num_indices

extern "C" __global__ void kernel_entry(int* global_array, int num_elements, int num_indices, unsigned long long seed1, unsigned long long seed2, int* output_indices) {
    unsigned long long state[2] = {seed1, seed2};
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_indices) return;

    // Generate a random index
    for (int r = 0; r < 64; ++r) {
        unsigned long long s0 = state[0];
        unsigned long long s1 = state[1];
        state[0] = s0 + s1;
        s1 ^= s0;
        state[1] = ((s1 << 58u) | (s1 >> 6u)) ^ s0 ^ (s1 << 13u);
    }

    unsigned long long index = state[0] % num_elements;

    // Introduce raw data race by removing __syncthreads()
    output_indices[idx] = global_array[index];
}
