// task: Identify peptides that undergo specific chemical modifications (char, reaction matching)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   peptide: input peptide sequence as a char array
// bounds: peptide length is at least 1 and no more than 1024 characters
// launch: grid-stride loop, block size of 32 threads

extern "C" __global__ void kernel_entry(char *peptide, int length, char reaction) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= length) return;

    // Shared memory to store the peptide
    __shared__ char shared_peptide[32];
    shared_peptide[threadIdx.x] = peptide[tid];
    __syncthreads();

    // Check for specific chemical modifications based on reaction type
    if (reaction == 'A') {
        if (shared_peptide[threadIdx.x] == 'C') {
            shared_peptide[threadIdx.x + 1] = 'Y';  // Out-of-bounds write here
        }
    } else if (reaction == 'B') {
        if (shared_peptide[threadIdx.x] == 'K') {
            shared_peptide[threadIdx.x + 1] = 'E';  // Out-of-bounds write here
        }
    }

    __syncthreads();
    peptide[tid] = shared_peptide[threadIdx.x];
}
