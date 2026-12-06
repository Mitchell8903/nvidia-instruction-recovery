// task: Vector element-wise bitwise XOR (C[i]=A[i]^B[i]) int
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: A, B, and C must be at least N elements long
// launch: Grid size is (N+255)/256, block size is 256

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed __syncthreads() to introduce race
        C[idx] = A[idx] ^ B[idx];
    }
}
