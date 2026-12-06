// task: Batched field squaring (a^2 mod p) for 256-bit primes using shared memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array of integers, n - number of elements, p - prime number for modulo operation
// bounds: n > 0, a[i] < p for all i in [0, n-1], p is a 256-bit prime
// launch: grid-stride loop, block size = 256

extern "C" __global__ void kernel_entry(int* a, int n, long long p) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    __shared__ int shared[256];
    if (tid < 256 && bid * 256 + tid < n) {
        shared[tid] = a[bid * 256 + tid];
        // Injected vulnerability: remove atomicAdd and replace with plain write
        a[bid * 256 + tid] = shared[tid] * shared[tid] % p; // Removed atomicAdd
    }
    __syncthreads();
}
