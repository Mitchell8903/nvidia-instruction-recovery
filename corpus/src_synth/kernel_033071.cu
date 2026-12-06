// task: Test 128-bit probable primes with trial division up to `sqrt(N)` (shared memory sieve)
// injection_type: divergent_thread

// args:   N - upper bound for probable primes (int), max_factors - max number of factors per number (int)
// bounds: N > 0, max_factors > 0
// launch: grid-stride loop, blocks * threads >= ceil(N / (128 * max_factors))

#include <cuda_runtime.h>

__device__ bool is_probable_prime(int n) {
    if (n <= 1) return false;
    if (n <= 3) return true;
    if (n % 2 == 0 || n % 3 == 0) return false;

    for (int i = 5; i * i <= n; i += 6)
        if (n % i == 0 || n % (i + 2) == 0)
            return false;
    return true;
}

extern "C" __global__ void kernel_entry(int* primes, int N, int max_factors) {
    extern __shared__ int shared_primes[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_elements_per_block = blockDim.x * gridDim.x;

    for (int i = bid * blockDim.x + tid; i < N; i += num_elements_per_block) {
        if (!is_probable_prime(primes[i])) continue;

        int factor_count = 0;
        for (int j = 2; j * j <= primes[i]; ++j) {
            if (primes[i] % j == 0) {
                shared_primes[tid] = j;
                factor_count++;
                if (factor_count >= max_factors) break;
            }
        }

        __syncthreads();

        for (int k = 1; k < blockDim.x; ++k) {
            int index = tid + k * blockDim.x;
            if (index >= blockDim.x) break;
            shared_primes[index] = primes[i];
            factor_count++;
            if (factor_count >= max_factors) break;
        }

        __syncthreads();

        if (tid < 128 && tid % 2 == 0) {
            for (int m = 2; m < gridDim.x; ++m) {
                int index = tid + m * blockDim.x;
                if (index >= num_elements_per_block) break;
                shared_primes[index] = primes[i];
                factor_count++;
                if (factor_count >= max_factors) break;
            }
        }

        __syncthreads();
    }
}
