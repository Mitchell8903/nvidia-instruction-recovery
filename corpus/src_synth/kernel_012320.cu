// task: Test if two int arrays have the same element counts (multiset equality).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - first array of ints, B - second array of ints, size - number of elements in each array
// bounds: Both arrays must be at least 'size' elements long.
// launch: Kernel must be launched with at least 'size' threads in a grid.

__device__ bool areEqual(int* A, int* B, int size) {
    for (int i = 0; i < size; ++i) {
        if (A[i] != B[i]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int size, bool* result) {
    __syncthreads(); // Remove this line
    *result = areEqual(A + blockIdx.x * blockDim.x, B + blockIdx.x * blockDim.x, blockDim.x);
}
