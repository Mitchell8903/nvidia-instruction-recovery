// task: Compute PAM250 similarity scores for amino acid pairs (int, texture memory lookup)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   score[19][19]: output similarity scores, aminos1[gridDim.x * blockDim.x]: input amino acids 1, aminos2[gridDim.y * blockDim.y]: input amino acids 2
// bounds: aminos1 and aminos2 are within valid amino acid indices (0-18)
// launch: gridDim.x * blockDim.x == number of unique amino acids for aminos1, gridDim.y * blockDim.y == number of unique amino acids for aminos2

__device__ int pam250_lookup(char a, char b) {
    // PAM250 substitution matrix
    static const short pam250[19][19] = {
        {  -4,   0,  -3,  -2, -10,  -6,  -3,  -2,  -1,  -1,  -2, -10,  -7,  -8,  -5,  -4,  -9,  -3,  -2 },
        {   0,  -2,  -3,  -1,   2,   2,  -1,  -1,  -1,  -1,   0,   2,   4,   6,   1,   1,   5,   0,   0 },
        {  -3,  -3,  -3,  -3,   7,   3,  -1,  -3,  -2,  -3,  -4,   6,   6,   9,   1,   0,   8,   0,   0 },
        {  -2,  -1,  -3,  -1,   3,   3,  -1,  -2,  -1,  -1,   2,   4,   6,   8,   1,   0,   7,   0,   0 },
        { -10,   2,   7,   3,  12,   8,   2,   1,   0,   0,  -4,   6,   9,  12,   5,   1,   13,  -4,  -6 },
        {  -6,   2,   3,   3,   8,   7,   0,   0,   0,   0,  -2,   4,   5,   7,   1,   0,   5,   0,   0 },
        {  -3,  -1,  -1,  -1,   2,   0,  -2,  -1,  -1,  -1,  -3,  -4,  -6,  -8,  -1,  -1,  -4,  -2,   0 },
        {  -2,  -1,  -3,  -2,   1,   0,  -2,  -3,  -2,  -2,  -3,  -6, -10, -12,  -2,  -1,  -4,  -2,   0 },
        {  -1,  -1,  -2,  -1,   0,   0,  -1,  -2,  -1,  -1,  -2,  -5,  -7, -10,  -2,  -1,  -3,  -1,   0 },
        {  -1,  -1,  -3,  -1,   0,   0,  -1,  -2,  -1,  -1,  -2,  -5,  -7, -10,  -2,  -1,  -3,  -1,   0 },
        {  -2,   0,  -4,   2,  -4,  -2,  -3,  -3,  -3,  -3,  -6,  -8,  -9, -11,  -2,  -1,  -7,  -2,   0 },
        { -10,   2,   6,   4,   6,   4,  -4, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -7,   4,   6,   6,   9,   5,  -6, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -8,   6,   9,   8,  12,   7,  -8, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -5,   1,   1,   1,   5,   1,  -1,  -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -4,   1,   0,   0,   1,   0,  -1,  -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -9,   5,   8,   7,  13,   5,  -4,  -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -3,   0,   0,   0,  -4,   0,  -2,  -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 },
        {  -2,   0,   0,   0,  -6,   0,   0,  -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10,  -2 }
    };
    return pam250[a][b];
}

extern "C" __global__ void kernel_entry(char* __restrict__ score, const char* __restrict__ aminos1, const char* __restrict__ aminos2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    for (long long j = 0; j < gridDim.y * blockDim.y; ++j) {
        char a = aminos1[idx];
        char b = aminos2[j];
        score[idx + j * (gridDim.x * blockDim.x)] = pam250_lookup(a, b); // OOB read: idx + j * (gridDim.x * blockDim.x)
    }
}
