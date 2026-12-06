// task: Subtract one set of genomic intervals from another.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - array of start positions, B - array of end positions, C - output array
// bounds: A and B must have the same length, C must have at least the same length as A
// launch: grid-stride loop with 1 block per interval
extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= A[gridDim.x - 1]) return;

    int start = A[idx];
    int end = B[idx];

    for (long long i = idx; i < gridDim.x - 1; ++i) {
        int nextStart = A[i + 1];
        if (nextStart > end) break;
        end = max(end, B[i + 1]);
    }

    C[idx] = start - end;
}
