// task: Calculate `max(A[i], B[i])` for two arrays (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, result - output array
// bounds: A and B are of same size, result is at least as large as A (or B)
// launch: Grid-stride loop over elements, block size multiple of number of elements per thread

extern "C" __global__ void kernel_entry(float* A, float* B, float* result, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(size)) {
        result[index] = max(A[index], B[index]);
    }
}
