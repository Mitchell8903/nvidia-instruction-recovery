// task: Batched modular square (A^2 mod N) for 1024-bit integers.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array of 1024-bit integers, N - modulus, result - output array for results
// bounds: A and N are arrays with length at least gridDim.x * blockDim.x, A[i] < N
// launch: At least one block, each block processes a single element

extern "C" __global__ void kernel_entry(const unsigned long long* A, const unsigned long long* N, unsigned long long* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned long long a = A[idx];
    unsigned long long n = N[idx];

    // Result computation
    unsigned long long temp = 0, carry = 0;
    for (int i = 0; i < 1024; ++i) {
        for (int j = 0; j < 1024; ++j) {
            unsigned long long bit_a = (a >> (1023 - i)) & 1;
            unsigned long long bit_n = (n >> (1023 - j)) & 1;
            temp += bit_a * bit_n;
        }
        carry <<= 1;
        if (temp >= n) {
            temp -= n;
            carry |= 1;
        }
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Store result
    result[idx] = temp;
}
