// task: Batched 2048-bit RSA unblinding (m = m' * r^-1 mod N).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   m' - blinded message, r^-1 - modular inverse of r, N - modulus, output - unblinded message
// bounds: m', r^-1, N are valid pointers to arrays; grid size determines batch size; block size is 256
// launch: gridDim.x * blockDim.x should be equal to the number of elements in the batch

extern "C" __global__ void kernel_entry(char* m_prime, char* r_inv, char* N, int N_size, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_size) return;

    // Initialize shared memory for intermediate results
    __shared__ char s_m_prime[256];
    __shared__ char s_r_inv[256];
    __shared__ char s_N[256];

    // Load data into shared memory
    s_m_prime[threadIdx.x] = m_prime[idx];
    s_r_inv[threadIdx.x] = r_inv[idx];
    s_N[threadIdx.x] = N[idx];
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Perform the modular multiplication
    char result = (s_m_prime[threadIdx.x] * s_r_inv[threadIdx.x]) % s_N[threadIdx.x];

    // Write the result back to global memory
    output[idx] = result;
}
