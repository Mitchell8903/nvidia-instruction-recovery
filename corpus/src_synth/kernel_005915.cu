// task: Batched 2048-bit big integer comparison (A == B).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - Pointer to array of first operand big integers, B - Pointer to array of second operand big integers, result - Output array for comparison results, numElements - Number of big integers in each array
// bounds: A, B, and result are properly allocated arrays with at least numElements * 256 / sizeof(int) elements. Each big integer is 2048 bits, represented as an array of 256 32-bit integers.
// launch: Grid size should be (numElements + blockDim.x - 1) / blockDim.x for optimal performance.

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* result, int numElements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numElements) return;

    bool isEqual = true;
    for (int i = 0; i < 256; ++i) {
        if (A[index * 256 + i] != B[index * 256 + i]) {
            isEqual = false;
            break;
        }
    }

    // Removed __syncthreads() to introduce race condition
    result[index] = isEqual ? 1 : 0;  // Race here with A and B accesses
}
