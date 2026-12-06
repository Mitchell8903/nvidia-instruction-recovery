// task: K-mer generation, storing `(k-mer, position, strand)` tuples.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to input DNA sequence data, type char*
//         input_size - size of the input DNA sequence, type int
//         kmer_size - size of K-mer, type int
// bounds: input_size > 0, kmer_size > 0, kmer_size <= input_size
// launch: gridDim.x * blockDim.x >= input_size

__device__ void generate_kmers(char* input_data, int input_size, int kmer_size, int kmer_index, char* output_kmer, int* output_position, bool* output_strand) {
    long long global_id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < input_size - kmer_size + 1) {
        for (int i = 0; i <= kmer_size; ++i) { // Modified line
            output_kmer[i] = input_data[global_id + i];
        }
        output_position[kmer_index] = global_id;
        output_strand[kmer_index] = (global_id % 2 == 0);
    }
}

extern "C" __global__ void kernel_entry(char* input_data, int input_size, int kmer_size, char* output_kmer, int* output_position, bool* output_strand) {
    long long global_id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < input_size - kmer_size + 1) {
        generate_kmers(input_data, input_size, kmer_size, global_id, output_kmer, output_position, output_strand);
    }
}
