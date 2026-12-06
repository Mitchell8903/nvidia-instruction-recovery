// task: Initialize an array of RNG states (unsigned int) for Philox4x32 using thread indices.
// injection_type: war_data_race

// args:   rng_states_out: output array of RNG states, seed: initial seed value, subsequence: subsequence index
// bounds: grid size * block size must be less than 2^63 / 128 to avoid overflow in calculation
// launch: gridDim.x * blockDim.x must be a multiple of 128

extern "C" __global__ void kernel_entry(unsigned int* rng_states_out, unsigned int seed, unsigned int subsequence) {
    const long long thread_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_index >= 0 && thread_index < gridDim.x * blockDim.x) {
        // Philox4x32 requires a 128-bit initial state
        unsigned int state[4] = {seed, subsequence, 0, 0};
        for (int i = 0; i < 4; ++i) {
            rng_states_out[thread_index * 4 + i] = state[i];
        }
    }
}
