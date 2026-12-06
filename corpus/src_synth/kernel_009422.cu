// task: Compute trinucleotide frequencies for a genomic region.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(char* dna_sequence, int sequence_length, char** output_frequencies) {
    extern __shared__ char shared_dna[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < sequence_length) {
        shared_dna[tid] = dna_sequence[gid];
    }
    __syncthreads();

    if (tid < 1024 && gid + tid < sequence_length - 2) {
        char trinucleotide[3] = {shared_dna[tid], shared_dna[tid + 1], shared_dna[tid + 2]};
        int count = 0;
        for (int i = 0; i < sequence_length; ++i) {
            if (i + 2 < sequence_length && dna_sequence[i] == trinucleotide[0] &&
                dna_sequence[i + 1] == trinucleotide[1] && dna_sequence[i + 2] == trinucleotide[2]) {
                count++;
            }
        }
        output_frequencies[tid][gid / 3 * 4 + 1] += count; // Out-of-bounds write
    }
}
