// task: Compute peptide average mass from amino acid sequence (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   aa_seq: input amino acid sequence (char), seq_len: length of the sequence (int)
// bounds: 0 <= i < seq_len, where aa_seq[i] is a valid amino acid code ('A'-'Z')
// launch: grid-stride loop over the amino acids, block size must be at least seq_len

__device__ double get_mass(char aa) {
    switch (aa) {
        case 'A': return 71.0371;
        case 'R': return 156.1012;
        case 'N': return 114.0821;
        case 'D': return 115.0219;
        case 'C': return 103.0093;
        case 'Q': return 128.0678;
        case 'E': return 129.0426;
        case 'G': return 57.0215;
        case 'H': return 137.0589;
        case 'I': return 113.0841;
        case 'L': return 113.0841;
        case 'K': return 128.0948;
        case 'M': return 131.0405;
        case 'F': return 147.0684;
        case 'P': return 97.0528;
        case 'S': return 87.0320;
        case 'T': return 101.0476;
        case 'W': return 186.0793;
        case 'Y': return 163.0633;
        case 'V': return 99.0685;
        default: return 0.0; // Invalid amino acid
    }
}

extern "C" __global__ void kernel_entry(const char* aa_seq, int seq_len, double* avg_mass) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < seq_len) {
        double mass = get_mass(aa_seq[idx]);
        atomicAdd(avg_mass, mass);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        avg_mass[0] /= static_cast<double>(seq_len);
    }
}
