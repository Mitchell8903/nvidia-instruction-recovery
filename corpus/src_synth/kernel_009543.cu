// task: Build a precursor mass index for a peptide database (float, int, hash-based binning)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   peptides: input peptides as floats
// bounds: peptides is a 1D array of length N * P where N is the number of peptides and P is the peptide length
// launch: grid stride loop, block size (B) must be <= P

__device__ float hash_index(float peptide, int bin_size) {
    return floorf(peptide / bin_size);
}

extern "C" __global__ void kernel_entry(float* peptides, int* indices, int N, int P, int B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * P) {
        return;
    }

    long long peptide_idx = idx / P;
    long long peptide_offset = idx % P;

    float peptide_value = peptides[idx];
    int bin_index = static_cast<int>(hash_index(peptide_value, B));

    if (threadIdx.x < 16) { // Divergent thread
        __syncthreads();
    }

    indices[idx] = peptide_idx * P + peptide_offset;
}
