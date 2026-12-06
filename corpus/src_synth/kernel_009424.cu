// task: Count single nucleotide polymorphisms (SNPs) across multiple samples.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_samples: pointer to device memory containing the nucleotide sequences
//         sample_count: number of samples
//         seq_length: length of each sequence
//         d_snps: pointer to device memory where SNP counts will be stored
// bounds: sample_count > 0, seq_length > 0
// launch: gridDim.x * blockDim.x >= sample_count * (seq_length - 1)

extern "C" __global__ void kernel_entry(char* d_samples, int sample_count, int seq_length, int* d_snps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(sample_count * (seq_length - 1))) {
        int sample_id = idx / (seq_length - 1);
        int pos = idx % (seq_length - 1);
        char base1 = d_samples[sample_id * seq_length + pos];
        char base2 = d_samples[sample_id * seq_length + pos + 1]; // Removed __syncthreads() here
        if (base1 != base2) {
            atomicAdd(&d_snps[sample_id], 1);
        }
    }
}
