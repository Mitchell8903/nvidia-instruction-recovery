// task: Sort k-mers using radix sort on their 64-bit values.
// injection_type: safe

#include <cuda_runtime.h>

// args:   kmers[] - array of 64-bit k-mers to sort
// bounds: kmers is a valid pointer, n_kmers is non-negative
// launch: grid size and block size can vary but must be large enough for all kmers
extern "C" __global__ void kernel_entry(char *kmers, int n_kmers) {
    extern __shared__ char shared_kmers[];
    char *smem_kmers = reinterpret_cast<char*>(shared_kmers);

    // Load data into shared memory
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_kmers) {
        smem_kmers[threadIdx.x] = kmers[idx];
    }
    __syncthreads();

    // Perform radix sort on shared memory
    for (int shift = 0; shift < 64; shift += 8) {
        unsigned char *bits = reinterpret_cast<unsigned char*>(&smem_kmers[threadIdx.x]);
        unsigned char bit = bits[shift / 8] >> (shift % 8) & 0xFF;

        if (bit == 1) {
            smem_kmers[threadIdx.x + blockDim.x] = kmers[idx];
            idx += blockDim.x;
            if (idx < n_kmers) {
                smem_kmers[threadIdx.x] = kmers[idx];
            }
        }
    }

    // Write sorted data back to global memory
    if (idx >= n_kmers) {
        return;
    }
    kmers[blockIdx.x * blockDim.x + threadIdx.x] = smem_kmers[threadIdx.x];
}
