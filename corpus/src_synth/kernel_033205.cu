// task: Perform batched 4096-bit Miller-Rabin tests (multiple blocks per candidate)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   candidates - input array of long long integers to test for primality
//         num_candidates - number of elements in the candidates array
//         bases - input array of long long integers representing the base values for the Miller-Rabin test
//         num_bases - number of base values in the bases array
// bounds: candidates and bases are non-null pointers, num_candidates and num_bases > 0
// launch: multiple blocks per candidate, threads per block = 128

__device__ bool isWitness(long long a, long long d, long long n) {
    if (a <= 1 || a >= n - 1) return true;
    long long x = 1;
    for (; d > 0; d >>= 1) {
        if (d & 1) x = (x * a % n + n) % n;
        a = (a * a % n + n) % n;
    }
    return x != 1 && x != n - 1;
}

__device__ bool millerRabin(long long candidate, const long long* bases, int num_bases) {
    if (candidate <= 1 || candidate == 4) return false;
    if (candidate == 2 || candidate == 3) return true;
    if (!(candidate & 1)) return false;

    long long d = candidate - 1;
    while (!(d & 1)) d >>= 1;

    for (int i = 0; i < num_bases && bases[i] < candidate; ++i) {
        if (isWitness(bases[i], d, candidate)) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(long long* candidates, int num_candidates, const long long* bases, int num_bases, bool* results) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_candidates) {
        bool result = millerRabin(candidates[index], bases, num_bases);
        // Remove __syncthreads() here
        results[index] = result;  // WAR data race introduced here
    }
}
