// task: Canonical k-mer generation (int, compare k-mer with its reverse complement, `__brev`)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   kmer: input k-mer to process
// bounds: kmer is a 32-bit integer representing a k-mer
// launch: grid-stride loop over all blocks and threads
extern "C" __global__ void kernel_entry(int* kmer) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warpId = tid / 32;
    const int laneId = tid % 32;

    // Load the k-mer into shared memory
    extern __shared__ int s_kmer[];
    s_kmer[tid] = kmer[bid * blockDim.x + tid];
    __syncthreads();

    // Reverse complement the k-mer using bitwise operations
    unsigned int rev_kmer = 0;
    for (int i = 0; i <= 32; ++i) { // Vulnerable line: changed '<' to '<='
        unsigned int bit = s_kmer[tid] & (1 << i);
        if (bit) {
            rev_kmer |= (1ULL << (31 - i));
        }
    }

    // Compare the k-mer with its reverse complement
    bool is_equal = (s_kmer[tid] == rev_kmer);

    // Store the result back to global memory
    kmer[bid * blockDim.x + tid] = is_equal ? 1 : 0;
}
