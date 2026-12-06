// task: In-place modular multiplication (A = A * B mod N) for 1024-bit integers.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to the first 1024-bit integer (char[128]), B - pointer to the second 1024-bit integer (char[128]), N - pointer to the modulus (char[128])
// bounds: A, B, and N must be valid pointers to 1024-bit integers. Each can be in global or shared memory.
// launch: Launch with a grid stride loop for in-place modular multiplication.

__device__ void mulMod(char *A, const char *B, const char *N, size_t idx) {
    __shared__ char A_sh[16], B_sh[16], N_sh[16];
    
    // Load A and B into shared memory
    for (int i = 0; i < 16; ++i) {
        A_sh[i] = A[idx * 16 + i];
        B_sh[i] = B[idx * 16 + i];
    }
    __syncthreads();
    
    // Initialize result in shared memory
    char result[16] = {0};
    
    // Perform modular multiplication
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            if (A_sh[i] & (1 << j)) {
                char temp[16];
                for (int k = 0; k < 16; ++k) {
                    temp[k] = B_sh[(i + j) % 16];
                }
                for (int k = 0; k < 16; ++k) {
                    result[k] += temp[k]; // Removed atomicAdd
                }
            }
        }
    }
    
    // Reduce result modulo N
    char carry[16] = {0};
    for (int i = 0; i < 16; ++i) {
        if ((carry[i] + result[i]) >= 16) {
            carry[(i + 1) % 16]++;
            result[i] -= 16;
        }
    }
    
    // Add N to result if carry is set
    for (int i = 0; i < 16; ++i) {
        if ((carry[i] + result[i]) >= 16) {
            carry[(i + 1) % 16]++;
            result[i] -= 16;
        }
    }
    
    // Store the result back to A
    for (int i = 0; i < 16; ++i) {
        A[idx * 16 + i] = result[i];
    }
}

extern "C" __global__ void kernel_entry(char *A, const char *B, const char *N, size_t numElements) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numElements; i += blockDim.x * gridDim.x) {
        mulMod(A, B, N, i);
    }
}
