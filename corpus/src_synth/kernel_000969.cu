// task: Element-wise logical XOR (C[i]=A[i] ^ B[i]), int32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args: A: input array 1, B: input array 2, C: output array, n: number of elements
// bounds: n > 0
// launch: (n + blockDim.x - 1) / blockDim.x threads in a block

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = A[idx] ^ B[idx]; // Removed the atomicAdd and simplified to a non-atomic write
    }
}
