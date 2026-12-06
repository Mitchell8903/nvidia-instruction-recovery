// task: Calculate Hamming distance for multiple pairs of 2-bit packed sequences.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: Pointer to input sequence X (char)
//         y: Pointer to input sequence Y (char)
//         result: Pointer to output Hamming distance results (int)
// bounds: None, assumes input arrays are properly allocated and padded.
// launch: Grid-stride loop over all pairs
extern "C" __global__ void kernel_entry(const char* x, const char* y, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return;

    char a = x[idx];
    char b = y[idx];
    int dist = __builtin_popcount(a ^ b);
    result[idx] = dist;

    // Grid-stride loop for the second half
    long long idx2 = blockIdx.x * blockDim.x + threadIdx.x + gridDim.x * blockDim.x / 2;
    if (idx2 >= gridDim.x * blockDim.x) return;

    char a2 = x[idx2];
    char b2 = y[idx2];
    int dist2 = __builtin_popcount(a2 ^ b2);
    result[idx2] = dist2;
}
