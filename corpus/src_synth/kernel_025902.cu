// task: Generate random masks for dropout layers in neural networks (booleans).
// injection_type: raw_data_race

// args:   dropout_prob: Probability of setting a mask element to 0, seed: Seed for random number generation, output_mask: Output buffer for the mask
// bounds: dropout_prob >= 0, dropout_prob <= 1, seed is any valid integer, output_mask has enough space for grid_size * block_size elements
// launch: gridSize = ceil(numElements / blockDim.x)

extern "C" __global__ void kernel_entry(float dropout_prob, unsigned long long seed, bool* output_mask) {
    const int thread_idx = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int grid_size = gridDim.x;
    const int num_threads = blockDim.x * grid_size;
    const long long global_idx = static_cast<long long>(block_idx) * blockDim.x + thread_idx;

    if (global_idx < num_threads) {
        unsigned long long rand_seed = seed ^ global_idx;
        for (int i = 0; i < 8; ++i) { // Generate enough random bits
            rand_seed *= 1664525;
            rand_seed += 1013904223;
        }
        float rand_value = *reinterpret_cast<float*>(&rand_seed);
        rand_value /= UINT_MAX;

        output_mask[global_idx] = (rand_value < dropout_prob) ? false : true;
    }
}
