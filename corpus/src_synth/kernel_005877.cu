// task: Batched big integer bitwise XOR (A ^ B) for 1024-bit values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of 1024-bit integers (pointer to char[128])
//        B - input array of 1024-bit integers (pointer to char[128])
//        C - output array for the result (pointer to char[128])
// bounds: A, B, and C must point to valid memory and have enough space for 1024-bit values
// launch: grid stride loop; block size should be power of two
extern "C" __global__ void kernel_entry(char* A, char* B, char* C) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure bounds check is done only once per thread
    if (bid >= 1024) return; // Assuming input/output arrays are of size 1024

    // Load data from global memory to shared memory
    __shared__ char sharedA[64];
    __shared__ char sharedB[64];
    unsigned int offset = bid * 8;
    sharedA[tid] = A[offset + tid / 8];
    sharedB[tid] = B[offset + tid / 8];

    // Perform bitwise XOR
    char result = sharedA[tid] ^ sharedB[tid];

    // Store the result back to global memory (WAW race introduced)
    C[bid] = result; // Removed the correct offset and removed the atomic operation
}
