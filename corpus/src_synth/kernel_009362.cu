// task: Identify runs of homozygosity (ROH) in genotype data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   geno_data: input genotype data as char (0, 1, or 2)
// bounds: geno_data is a 2D array with dimensions [num_snps][num_individuals]
// launch: grid-stride loop over individuals, block size should be [32, 32]

__device__ __forceinline__ bool is_homozygous(char genotype) {
    return genotype == 0 || genotype == 2;
}

extern "C" __global__ void kernel_entry(const char* geno_data, int num_snps, int num_individuals, char* roh_mask) {
    const int individual_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (individual_id >= num_individuals) {
        return;
    }

    for (long long snp_idx = blockIdx.y * blockDim.y + threadIdx.y; snp_idx < num_snps; snp_idx += blockDim.y * gridDim.y) {
        char current_genotype = geno_data[snp_idx * num_individuals + individual_id];
        bool is_current_homozygous = is_homozygous(current_genotype);

        if (snp_idx == 0) {
            roh_mask[individual_id * num_snps + snp_idx] = is_current_homozygous ? 1 : 0;
        } else {
            char previous_genotype = geno_data[(snp_idx - 1) * num_individuals + individual_id]; // OOB READ HERE
            bool is_previous_homozygous = is_homozygous(previous_genotype);

            if (is_current_homozygous == is_previous_homozygous) {
                roh_mask[individual_id * num_snps + snp_idx] = roh_mask[individual_id * num_snps + snp_idx - 1];
            } else {
                roh_mask[individual_id * num_snps + snp_idx] = is_current_homozygous ? 1 : 0;
            }
        }
    }

    __syncthreads();
}
