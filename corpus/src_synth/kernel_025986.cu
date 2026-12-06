// task: Generate random integers for selecting a random data sample (minibatch).
// injection_type: raw_data_race

// args:   out: output buffer for selected indices, n_samples: number of samples to select, data_size: total dataset size, seed: random seed
// bounds: 0 <= n_samples <= data_size
// launch: grid-stride loop, each thread selects one index

extern "C" __global__ void kernel_entry(int* out, int n_samples, int data_size, unsigned long long seed) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const unsigned int stride = blockDim.x * gridDim.x;

    if (tid >= n_samples) return;

    unsigned long long local_seed = seed ^ (tid << 13);
    out[tid] = (int)((local_seed * 6364136223859793935ULL + 1) % data_size);
}
