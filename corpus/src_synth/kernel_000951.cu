// task: Element-wise absolute difference (C[i]=abs(A[i]-B[i])), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args: A - input array 1, B - input array 2, C - output array, size - number of elements
// bounds: A, B, and C must be at least 'size' elements long, size > 0
// launch: Any valid grid/block configuration
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Injection here
        C[idx] = fabsf(A[idx] - B[idx]);
    }
}
