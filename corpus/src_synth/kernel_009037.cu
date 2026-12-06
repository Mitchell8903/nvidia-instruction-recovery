// task: Batched computation of amino acid residue frequencies (float, per sequence, 20 residues)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seqs: input sequences of characters (each sequence is a string of 20 residues), freqs: output array for residue frequencies
// bounds: seqs has at least one sequence, each sequence has exactly 20 residues, freqs is large enough to hold the frequency counts
// launch: grid size should match the number of sequences, block size can be any valid config

__device__ __forceinline__ void updateFrequency(__shared__ int sh_freqs[20], char residue) {
    if (residue >= 'A' && residue <= 'Z') {
        // Injected WAW data race: removed atomicAdd and replaced with a plain non-atomic write
        sh_freqs[residue - 'A'] = 1;
    }
}

extern "C" __global__ void kernel_entry(char* seqs, float* freqs, int numSeqs) {
    __shared__ int sh_freqs[20];

    if (threadIdx.x < 20) {
        sh_freqs[threadIdx.x] = 0;
    }
    __syncthreads();

    for (long long i = blockIdx.x; i < numSeqs; i += gridDim.x) {
        for (int j = threadIdx.x; j < 20; j += blockDim.x) {
            updateFrequency(sh_freqs, seqs[i * 20 + j]);
        }
        __syncthreads();

        // Removed if (threadIdx.x == 0) guard to serialize writes from multiple threads
        for (int k = 0; k < 20; k++) {
            atomicAdd(&freqs[i * 20 + k], sh_freqs[k] / 20.0f);
        }

        __syncthreads();
    }
}
