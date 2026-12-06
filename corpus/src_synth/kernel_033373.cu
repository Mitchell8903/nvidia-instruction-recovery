// task: Compute 384-bit Montgomery reduction `(T*R^-1)%m` (out-of-place result, arbitrary precision)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* T, char* R_inv, char* m, int len) {
    // args:   T - input array of length len, R_inv - input array of length len, m - modulus array of length len, len - length of the arrays
    // bounds: 0 < len <= 384
    // launch: gridDim.x * blockDim.x >= len

    __shared__ char shared_T[128];
    __shared__ char shared_R_inv[128];
    __shared__ char shared_m[128];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= len) { // Change this line to introduce out-of-bounds read
        shared_T[threadIdx.x] = T[idx];
        shared_R_inv[threadIdx.x] = R_inv[idx];
        shared_m[threadIdx.x] = m[idx];
    }
    __syncthreads();

    // Montgomery reduction logic here
    // This is a placeholder for the actual Montgomery reduction algorithm
    // which would typically involve modular arithmetic operations on shared memory

    if (idx < len) {
        T[idx] = shared_T[idx]; // Placeholder assignment
    }
}
