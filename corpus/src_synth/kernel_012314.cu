// task: Intersection of two int arrays, storing elements and their source (A or B).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array A, B: input array B, lenA: length of A, lenB: length of B, result: output array, sources: output array indicating source (0 for A, 1 for B)
// bounds: lenA >= 0, lenB >= 0
// launch: grid-stride loop over the maximum of lenA and lenB

__device__ bool contains(int* arr, int len, int val) {
    for (int i = 0; i < len; ++i) {
        if (arr[i] == val) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int lenA, int lenB, int* result, char* sources) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA && idx >= lenB) return;

    if (contains(A, lenA, idx)) {
        __syncthreads(); // Divergent barrier
        result[idx] = idx;
        sources[idx] = 0;
    } else if (contains(B, lenB, idx)) {
        result[idx] = idx;
        sources[idx] = 1;
    }
}
