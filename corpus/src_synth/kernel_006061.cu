// task: Batched generation of random int16_t polynomials for Kyber public key.
// injection_type: oob_write

#include <cuda_runtime.h>

#define POLY_LEN 256

__device__ int16_t gen_random_int16() {
    // Pseudo-random number generation using XORShift algorithm
    __shared__ unsigned long long seed;
    if (threadIdx.x == 0) {
        seed = clock64(); // Initialize seed with high-resolution clock
    }
    __syncthreads();

    for (int i = threadIdx.x; i < sizeof(seed); i += blockDim.x) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
    }
    __syncthreads();

    return static_cast<int16_t>(seed % 32768);
}

extern "C" __global__ void kernel_entry(int16_t *out, int num_polys) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_polys)) return;

    for (int i = 0; i <= POLY_LEN; ++i) { // Change '<' to '<='
        out[idx * POLY_LEN + i] = gen_random_int16();
    }
}
