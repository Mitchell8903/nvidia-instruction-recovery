// task: Batched field addition (a+b mod p) for 256-bit primes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* a, char* b, char* c, int numElements, long long prime) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    for (long long i = static_cast<long long>(bid) * static_cast<long long>(stride) + tid; i < static_cast<long long>(numElements); i += static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x)) {
        c[i] = static_cast<char>((static_cast<unsigned int>(a[i]) + static_cast<unsigned int>(b[i])) % prime);
    }
}
