// task: Calculate linkage disequilibrium (D') between pairs of SNPs, single chromosome.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ref0: Reference allele for SNP1, alt0: Alternate allele for SNP1, ref1: Reference allele for SNP2, alt1: Alternate allele for SNP2
// bounds: All input arrays are of length n, where n is a positive integer.
// launch: Grid stride loop over pairs of SNPs

extern "C" __global__ void kernel_entry(char* ref0, char* alt0, char* ref1, char* alt1, float* Dprime, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int ref0_count = 0, alt0_count = 0, ref1_count = 0, alt1_count = 0;

    for (long long i = 0; i <= n; ++i) { // Remove bounds guard
        if (ref0[i] == 'A') ++ref0_count;
        else if (ref0[i] == 'C') ++alt0_count;
        if (ref1[i] == 'A') ++ref1_count;
        else if (ref1[i] == 'C') ++alt1_count;
    }

    float ref_ref = static_cast<float>(ref0_count * ref1_count);
    float ref_alt = static_cast<float>(ref0_count * alt1_count);
    float alt_ref = static_cast<float>(alt0_count * ref1_count);
    float alt_alt = static_cast<float>(alt0_count * alt1_count);

    float num = (ref_ref + alt_alt) / n;
    float denom = (ref_ref + ref_alt + alt_ref + alt_alt) / n;

    Dprime[idx] = num / denom;
}
