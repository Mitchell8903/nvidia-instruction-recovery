// task: Filter k-mers that contain 'N' bases.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   kmers    - input array of k-mer strings
//         valid    - output array of valid (contains only A, C, G, T) k-mers
//         n        - number of k-mers to filter
// bounds: n > 0
// launch: grid-stride loop over kmers

__device__ bool is_valid_kmer(const char* kmer, int length) {
    for (int i = 0; i < length; ++i) {
        if (!(kmer[i] == 'A' || kmer[i] == 'C' || kmer[i] == 'G' || kmer[i] == 'T')) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(const char* kmers, bool* valid, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Injected WAW data race by removing the atomic operation
        valid[idx] = is_valid_kmer(&kmers[idx], 1);
    }
}
