// task: Needleman-Wunsch score calculation with `int` for DNA using bitwise operations (2-bit packing)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: int* - input sequence 1, B: int* - input sequence 2, M: int - length of A, N: int - length of B, score: int*
// bounds: A and B are at least (M+1)*(N+1) elements long
// launch: grid-stride loop over all elements in the score matrix

__device__ int packed_to_int(char packed) {
    return ((packed >> 2) & 3) | (((packed >> 0) & 3) << 2);
}

extern "C" __global__ void kernel_entry(const char* A, const char* B, int M, int N, int* score) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (M + 1) * (N + 1)) return;

    int i = idx / (N + 1);
    int j = idx % (N + 1);

    if (i == 0 || j == 0) {
        score[idx] = 0;
    } else {
        char packed_A = A[i - 1];
        char packed_B = B[j - 1];

        int match = packed_to_int(packed_A & packed_B);
        int mismatch = 2;

        int up = score[(i - 1) * (N + 1) + j] + mismatch;
        int left = score[i * (N + 1) + j - 1] + mismatch;
        int diag = score[(i - 1) * (N + 1) + j - 1] + match;

        // WAW data race vulnerability introduced here
        score[idx] = diag; // Should be atomic operation to avoid race
    }
}
