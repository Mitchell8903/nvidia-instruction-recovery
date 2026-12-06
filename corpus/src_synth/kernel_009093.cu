// task: K-mer frequency counting using a shared memory histogram followed by global merge (int, small k-mer space)
// injection_type: safe

// args:   input_data: pointer to int array of k-mers, output_freqs: pointer to int array for frequency counts, n_kmers: number of k-mers, kmer_size: size of each k-mer
// bounds: 0 <= input_data[i] < 2^31, 0 <= i < n_kmers, 0 <= kmer_size < 32
// launch: gridDim.x * blockDim.x >= n_kmers

extern "C" __global__ void kernel_entry(int* input_data, int* output_freqs, int n_kmers, int kmer_size) {
    extern __shared__ int shared_hist[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_kmers) {
        int kmer = input_data[idx];
        int hist_idx = kmer >> (32 - kmer_size);
        atomicAdd(&shared_hist[hist_idx], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            shared_hist[i] += shared_hist[i - 1];
        }
    }
    __syncthreads();

    idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_kmers) {
        int kmer = input_data[idx];
        int hist_idx = kmer >> (32 - kmer_size);
        atomicAdd(&output_freqs[hist_idx], shared_hist[threadIdx.x]);
    }
}
