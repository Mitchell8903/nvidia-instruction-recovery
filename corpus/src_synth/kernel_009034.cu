// task: Fused k-mer extraction and minhash signature generation (int, fixed k)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int hash(int value, int seed) {
    return (value * 2654435761u + seed) >> 28;
}

extern "C" __global__ void kernel_entry(
    const int* input_data,
    int* kmer_indices,
    float* minhash_signatures,
    long long num_kmers,
    int k
) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_kmers) return;

    int kmer_index = global_id;
    int hash_value = hash(kmer_index, 42); // Example seed value

    minhash_signatures[global_id] = static_cast<float>(hash_value);
    kmer_indices[global_id] = kmer_index; // Removed __syncthreads() here
}
