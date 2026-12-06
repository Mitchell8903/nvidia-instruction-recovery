// task: Union of two sorted int arrays, where A is much smaller than B.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array A, B - input array B, C - output array, sizeA - size of A, sizeB - size of B
// bounds: A and B are sorted in ascending order; sizeA << sizeB
// launch: 1 block with (sizeA + sizeB) threads
extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int sizeA, int sizeB) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= sizeA + sizeB) return;

    if (index < sizeA) {
        C[index] = A[index];
    } else {
        C[index] = B[index - sizeA];  // OOB READ: shift read index by +1
    }
}
