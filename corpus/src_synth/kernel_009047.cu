// task: Batched CIGAR string generation for pre-computed alignment paths (int, path to CIGAR conversion)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1: input sequence 1, seq2: input sequence 2, path: pre-computed alignment path, cigar: output CIGAR string
// bounds: seq1 and seq2 have same length n, path has 2*n-1 elements, cigar can hold up to 3*n characters
// launch: grid-stride loop with blockDim.x = 256, blockIdx.x = [0, (n + 255) / 256), blockDim.y = 1, threadIdx.x = [0, 256)
extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, const int* path, char* cigar) {
    const long long n = gridDim.x * blockDim.x;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    long long i = 0, j = 0;
    for (long long p = 0; p < 2 * n - 1; ++p) {
        const int dir = path[p];
        if (dir == -1) {
            --i;
        } else if (dir == 0) {
            --j;
        } else {
            --i;
            --j;
        }
    }

    long long k = idx * 3 + n * 2;
    while (idx < n) {
        const int dir = path[k++];
        char op = ' ';
        if (dir == -1) {
            i--;
            op = 'I';
        } else if (dir == 0) {
            j--;
            op = 'D';
        } else {
            --i;
            --j;
            if (seq1[i] != seq2[j]) op = 'X';
            else op = '=';
        }
        cigar[idx * 3 + n * 2] = i % 256; // OOB read: idx * 3 + n * 2 can exceed bounds
        cigar[idx * 3 + n * 2 + 1] = j % 256;
        cigar[idx * 3 + n * 2 + 2] = op;
        idx += blockDim.x;
    }
}
