// task: Union of two sorted arrays of (int, float) tuples.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a1: Pointer to first sorted array of int floats
//         a2: Pointer to second sorted array of int floats
//         b:  Output buffer for union of arrays
// bounds: a1 and a2 must be sorted, lengths are non-negative
// launch: Grid size is (lengths of a1 + a2 + 1) / blockDim.x, block size can vary

extern "C" __global__ void kernel_entry(const int* a1, const float* f1, const int* a2, const float* f2, int* b, float* fb, int length_a1, int length_a2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length_a1 + length_a2) return;

    if (threadIdx.x % 2 == 0) { // divergent thread path
        b[idx] = a1[idx];
        fb[idx] = f1[idx];
    } else {
        b[idx] = a2[idx - length_a1];
        fb[idx] = f2[idx - length_a1];
    }
    __syncthreads(); // barrier inside the divergent branch
}
