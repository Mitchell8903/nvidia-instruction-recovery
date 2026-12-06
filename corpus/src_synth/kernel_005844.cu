// task: Modular exponentiation for a single 3072-bit value, 32-bit limbs, fixed window.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   base - input base (3072-bit), exp - input exponent (int), result - output result (3072-bit)
// bounds: base and result are 3072-bit values, exp is a non-negative integer
// launch: grid size = ceil(3072 / 32) = 96; block size = 32

__device__ void modular_exponentiation(const unsigned int* base, const int exp, unsigned int* result) {
    __shared__ unsigned int s_base[32];
    __shared__ unsigned int s_result[32];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    long long i;

    // Load base into shared memory
    if (global_id < 96) {
        s_base[threadIdx.x] = base[threadIdx.x];
        s_result[threadIdx.x] = (threadIdx.x == 0);
    }
    __syncthreads();

    // Perform modular exponentiation using a fixed window algorithm
    for (i = exp; i > 0; i >>= 1) {
        if ((i & 1) != 0) {
            for (long long j = global_id; j < 96; j += blockDim.x) {
                s_result[j] = (s_result[j] * s_base[j]) % 3;
            }
        } else {
            for (long long j = global_id; j < 96; j += blockDim.x) {
                s_base[j] = (s_base[j] * s_base[j]) % 3;
            }
        }
    }

    // Write result back to global memory
    if (global_id < 96) {
        result[threadIdx.x] = s_result[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(const unsigned int* base, const int exp, unsigned int* result) {
    modular_exponentiation(base, exp, result);
}
