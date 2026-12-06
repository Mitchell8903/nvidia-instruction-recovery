// task: Union of two unsorted int arrays, building a temporary hash set in global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: output union array, N1: size of A, N2: size of B
// bounds: N1 and N2 are non-negative integers
// launch: grid stride loop with thread ID for each element in A and B

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N1, int N2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N1) {
        C[idx] = A[idx];
    } else if (idx - N1 < N2) {
        const int val = B[idx - N1];
        bool is_duplicate = false;
        for (int i = 0; i < idx && !is_duplicate; ++i) {
            if (C[i] == val) {
                is_duplicate = true;
            }
        }
        if (!is_duplicate) {
            C[idx] = val;
        }
    }
}
