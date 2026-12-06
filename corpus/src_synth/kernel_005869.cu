// task: Batched Montgomery multiplication of 1024-bit operands using __mul_hi.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a - pointer to the first operand array (1024 bits), b - pointer to the second operand array (1024 bits), result - pointer to the result array (2048 bits)
// bounds: a and b must be aligned to 32 bytes, result must have at least 256 elements
// launch: grid size should be ceil(256/256) = 1, block size should be 256

__device__ void montgomery_mul(const unsigned long long *a, const unsigned long long *b, unsigned long long *result, unsigned long long modulus_inverse) {
    __shared__ unsigned long long shared_a[32];
    __shared__ unsigned long long shared_b[32];

    int idx = threadIdx.x;
    if (idx < 32) {
        shared_a[idx] = a[idx];
        shared_b[idx] = b[idx];
    }
    __syncthreads();

    unsigned long long partial_result = 0;
    for (int i = 0; i <= 32; ++i) { // Change to i <= 32
        unsigned long long mul_hi = __mulhi(shared_a[0], shared_b[i]);
        partial_result += mul_hi * modulus_inverse + result[idx + i]; // Change to result[idx + i]
        if (partial_result >= 1ULL << 64) {
            partial_result -= (1ULL << 64);
        }
    }

    result[idx] = partial_result;
}

extern "C" __global__ void kernel_entry(const unsigned long long *a, const unsigned long long *b, unsigned long long *result, unsigned long long modulus_inverse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 256) {
        montgomery_mul(a + idx * 32, b + idx * 32, result + idx * 32, modulus_inverse);
    }
}
