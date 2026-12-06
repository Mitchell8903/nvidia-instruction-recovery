// task: Verify 512-bit strong prime property for a candidate number
// injection_type: safe

#include <cuda_runtime.h>

// args:   candidate - candidate number to verify, prime_length - length of the prime in bits
// bounds: candidate must be a positive integer, prime_length must be a multiple of 8 and between 512 and 4096
// launch: grid stride loop, block size must be at least 32

__device__ bool is_prime_bit(long long bit) {
    if (bit < 2) return false;
    for (long long i = 2; i * i <= bit; ++i) {
        if (bit % i == 0) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(unsigned char* candidate, int prime_length) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= prime_length / 8) return;

    unsigned char bit = (candidate[index / 8] >> (index % 8)) & 1;
    bool is_prime = is_prime_bit(bit);

    // Write result back to shared memory for later reduction
    __shared__ int shared_result[32];
    shared_result[threadIdx.x] = is_prime ? 1 : 0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_result[threadIdx.x] += shared_result[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        candidate[prime_length / 8 - 1] = (candidate[prime_length / 8 - 1] & ~(1 << (prime_length % 8))) | (shared_result[0] << (prime_length % 8));
    }
}
