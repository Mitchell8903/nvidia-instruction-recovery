// task: Calculate peptide hydrophobicity index (float, Kyte-Doolittle)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input peptide sequence as char array, len: length of the sequence
// bounds: data must be null-terminated, len must be at least 1
// launch: gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(char* data, int len, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        char amino_acid = data[idx];
        switch (amino_acid) {
            case 'A': output[idx] = 1.8f; break;
            case 'R': output[idx] = -4.5f; break;
            case 'N': output[idx] = -3.5f; break;
            case 'D': output[idx] = -3.5f; break;
            case 'C': output[idx] = 2.5f; break;
            case 'Q': output[idx] = -3.5f; break;
            case 'E': output[idx] = -3.5f; break;
            case 'G': output[idx] = -0.4f; break;
            case 'H': output[idx] = -3.2f; break;
            case 'I': output[idx] = 4.5f; break;
            case 'L': output[idx] = 3.8f; break;
            case 'K': output[idx] = -3.9f; break;
            case 'M': output[idx] = 1.9f; break;
            case 'F': output[idx] = 2.8f; break;
            case 'P': output[idx] = -1.6f; break;
            case 'S': output[idx] = -0.8f; break;
            case 'T': output[idx] = -0.7f; break;
            case 'W': output[idx] = -0.9f; break;
            case 'Y': output[idx] = -1.3f; break;
            case 'V': output[idx] = 4.2f; break;
            default: output[idx] = 0.0f; break; // unknown amino acid
        }
    }
    if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence
}
