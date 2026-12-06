// task: Difference of two sorted `unsigned short` arrays (A \ B).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - Pointer to the first sorted array
//         B - Pointer to the second sorted array
//         out - Pointer to the output array where the difference will be stored
// bounds: A and B are sorted, no duplicate elements in each array, A is larger than or equal to B
// launch: Grid size should be at least 1 block size; Block size should be adjusted based on data size
extern "C" __global__ void kernel_entry(const unsigned short* A, const unsigned short* B, unsigned short* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long maxIdxA = gridDim.x * blockDim.x;

    while (idx < maxIdxA) {
        if (A[idx] == B[idx]) {
            ++idx;
        } else if (A[idx] > B[idx]) {
            out[idx + 1] = A[idx]; // Out-of-bounds write
            idx += blockDim.x; // Move multiple threads ahead to handle duplicates
        } else {
            break; // Remaining elements in A are already smaller than all elements in B
        }
    }
}
