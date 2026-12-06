// task: Intersection of two `int8` arrays, extracting common bytes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, result: output array, size: number of elements
// bounds: A and B must be at least 'size' elements long; result must have space for 'size' elements
// launch: Grid-stride loop with each thread processing one element

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int8_t* result, size_t size) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size) {
        for (size_t i = 0; i <= size; ++i) { // Vulnerability: changed '<' to '<='
            if (A[tid] == B[i]) {
                result[tid] = A[tid];
                __syncthreads();
                break;
            }
        }
    }
}
