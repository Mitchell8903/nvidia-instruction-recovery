// task: Union of two sorted unsigned int arrays, in-place compacting of A then B.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input/output array A (unsigned int), sizeA - number of elements in A
// bounds: A must be large enough to hold both arrays, sizeA >= sizeB
// launch: One block per element in B, with grid stride through B

__device__ unsigned int find_insertion_point(unsigned int* A, long long i, unsigned int value) {
    long long left = 0;
    long long right = i - 1;
    while (left <= right) {
        long long mid = left + (right - left) / 2;
        if (A[mid] < value) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(unsigned int* A, long long sizeA, unsigned int* B, long long sizeB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeB) {
        return;
    }

    unsigned int value = B[idx];
    long long insertion_point = find_insertion_point(A, sizeA, value);
    
    // Shift elements in A to the right
    for (long long j = sizeA - 1; j > insertion_point; --j) {
        A[j] = A[j - 1];
    }
    A[insertion_point + 1] = value;  // Out-of-bounds write

    __syncthreads();
}
