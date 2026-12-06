// task: Difference of three sorted int arrays (A \ (B U C)) to a single sorted output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: input array 3, out: output array
// bounds: A, B, C must be sorted and have non-negative elements, lengths are provided as separate arguments
// launch: Grid-stride loop with one block per element of the output array

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int* out, int lenA, int lenB, int lenC) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA) return;

    int a = A[idx];
    bool inB = false, inC = false;

    // Check if a is in B
    for (int i = 0; i < lenB && !inB; ++i) {
        if (a == B[i]) {
            inB = true;
        } else if (a < B[i]) {
            break;
        }
    }

    // Check if a is in C
    for (int i = 0; i < lenC && !inC; ++i) {
        if (a == C[i]) {
            inC = true;
        } else if (a < C[i]) {
            break;
        }
    }

    if (!inB && !inC) {
        out[idx] = a;
    } else {
        out[idx] = -1; // Indicates not in either B or C
    }

    __syncthreads(); // Introduce barrier divergence
}
