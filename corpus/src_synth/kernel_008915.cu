// task: Populate sparse scoring matrix based on BLOSUM62 (int, amino acid pairs)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* scores, const char* seq1, const char* seq2, int len1, int len2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i <= len1 && j <= len2) { // Change to allow out-of-bounds access
        char a = seq1[i];
        char b = seq2[j];

        int score = 0;
        switch (a) {
            case 'A': 
                switch (b) {
                    case 'A': score = 4; break;
                    case 'C': score = -3; break;
                    // ... (other cases for BLOSUM62)
                    default: score = -4; break;
                }
                break;
            // ... (other cases for BLOSUM62)
            default:
                score = -4;
                break;
        }

        scores[i * len2 + j] = score; // Write one past the end
    }
}
