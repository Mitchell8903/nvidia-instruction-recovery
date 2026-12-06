// task: Determine allele specific expression from RNA-seq reads and known genotypes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   reads: array of RNA-seq read counts (int)
//         geno:  array of known genotypes (char)
//         out:   output array for allele-specific expression (float)
// bounds: reads, geno, and out have the same length
// launch: grid-stride loop over reads, block size determined by launch config

extern "C" __global__ void kernel_entry(int* reads, char* geno, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= reads) return;  // Removed bounds guard
    int read_count = reads[idx];
    char genotype = geno[idx];

    float allele_expr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    
    switch (genotype) {
        case 'A':
            allele_expr[0] = read_count;
            break;
        case 'T':
            allele_expr[1] = read_count;
            break;
        case 'C':
            allele_expr[2] = read_count;
            break;
        case 'G':
            allele_expr[3] = read_count;
            break;
        default:
            return; // Invalid genotype
    }

    out[idx * 4 + 0] = allele_expr[0];
    out[idx * 4 + 1] = allele_expr[1];
    out[idx * 4 + 2] = allele_expr[2];
    out[idx * 4 + 3] = allele_expr[3];
}
