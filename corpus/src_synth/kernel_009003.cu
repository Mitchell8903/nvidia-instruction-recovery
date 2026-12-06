// task: Calculate GC content for a batch of DNA sequences (float, per sequence)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sequences: pointer to DNA sequences (char*), num_sequences: number of sequences (int), sequence_lengths: lengths of sequences (int*), gc_content: output array for GC content (float*)
// bounds: 0 <= i < num_sequences, 0 <= j < sequence_lengths[i]
// launch: at least one thread per base pair in all sequences

__device__ float calculate_gc(char nucleotide) {
    return (nucleotide == 'G' || nucleotide == 'C') ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(char* sequences, int num_sequences, int* sequence_lengths, float* gc_content) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_sequences) {
        for (int j = 0; j < sequence_lengths[idx]; ++j) {
            gc_content[idx] += calculate_gc(sequences[j]); // WAW race here
        }
        gc_content[idx] /= sequence_lengths[idx];
    }
}
