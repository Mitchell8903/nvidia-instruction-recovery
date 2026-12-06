// task: Batched Kyber decryption: s^T * c1 + c2, where s is vector of polynomials.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   s: Pointer to input polynomial coefficients (char[1232])
//         c1: Pointer to input ciphertext part 1 (char[1088])
//         c2: Pointer to input ciphertext part 2 (char[1232])
//         out: Pointer to output decrypted polynomial coefficients (char[1232])
// bounds: Each input/output buffer has a fixed size of 1232 bytes.
// launch: Kernel must handle any positive grid/block size without bounds errors.

extern "C" __global__ void kernel_entry(const char* s, const char* c1, const char* c2, char* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1232) return;

    long long sum = static_cast<long long>(c1[idx]) + static_cast<long long>(c2[idx]);
    __syncthreads(); // Added synchronization barrier
    sum -= static_cast<long long>(s[idx]);
    out[idx] = static_cast<char>(sum);
}
