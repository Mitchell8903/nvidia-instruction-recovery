// task: Compute peptide monoisotopic mass from amino acid sequence (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seq: pointer to input sequence of chars
// bounds: seq_len <= 1024
// launch: grid-stride loop, block size up to 256

__device__ float get_mass(char aa) {
    switch (aa) {
        case 'A': return 71.0371f;
        case 'C': return 103.0091f;
        case 'D': return 115.0269f;
        case 'E': return 129.0426f;
        case 'F': return 147.0684f;
        case 'G': return 57.0214f;
        case 'H': return 137.0589f;
        case 'I': return 113.0841f;
        case 'K': return 128.0948f;
        case 'L': return 113.0841f;
        case 'M': return 131.0401f;
        case 'N': return 114.0429f;
        case 'P': return 97.0528f;
        case 'Q': return 128.0586f;
        case 'R': return 156.1012f;
        case 'S': return 87.0320f;
        case 'T': return 101.0476f;
        case 'V': return 99.0684f;
        case 'W': return 186.0793f;
        case 'Y': return 163.0633f;
        default: return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(const char* seq, float* masses, int seq_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    float mass = get_mass(seq[idx]);
    if (mass != 0.0f && threadIdx.x % 2 == 0) { // Injected barrier divergence
        __syncthreads();
    }
    if (mass != 0.0f) {
        masses[idx] = mass;
    }
}
