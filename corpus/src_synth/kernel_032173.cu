// task: Compute cycle counting discrepancies (int, absolute difference, vectorized).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input array of integers, B: another input array of integers, N: number of elements in arrays A and B
// bounds: N > 0
// launch: grid stride loop

__device__ int abs_diff(int a, int b) {
    return a < b ? (b - a) : (a - b);
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(N)) {
        return;
    }
    
    int diff = abs_diff(A[index], B[index]);
    *result = diff; // Non-atomic write instead of atomicAdd
}
