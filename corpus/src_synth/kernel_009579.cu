// task: Generate a map of peptide-to-protein mapping (int, atomic CAS)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* peptides, int* proteins, int n_peptides) {
    const int thread_idx = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (long long peptide_idx = static_cast<long long>(block_idx) * blockDim.x + thread_idx;
         peptide_idx <= n_peptides; // Change this from < to <=
         peptide_idx += total_threads) {
        int peptide = peptides[peptide_idx]; // Change this from peptide_idx to peptide_idx + 1
        if (peptide >= 0 && peptide < proteins[0]) {
            atomicCAS(&proteins[1], -1, peptide);
        }
    }
}
