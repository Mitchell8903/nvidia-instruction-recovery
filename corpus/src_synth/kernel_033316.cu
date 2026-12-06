// task: Perform batched 4096-bit Miller-Rabin tests (one candidate per thread, simple bases)
// injection_type: safe

// args:   candidates: pointer to array of 4096-bit candidates (char[512])
// bounds: candidates is at least gridDim.x * blockDim.x elements
// launch: one block per thread

#include <cuda_runtime.h>

__device__ bool miller_rabin_test(char* candidate, long long d, int a) {
    long long x = 1;
    for (long long i = 0; i < d; ++i) {
        x = (x * x) % 4096;
    }
    return x == 1 || x == 3;
}

extern "C" __global__ void kernel_entry(char* candidates, int num_candidates, char* bases, int* results) {
    const long long candidate_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate_idx >= num_candidates) {
        return;
    }

    char* candidate = candidates + candidate_idx * 512;
    char base = bases[candidate_idx];
    int a = static_cast<int>(base);
    
    long long d = (4096 - 1) / a;
    bool is_prime = miller_rabin_test(candidate, d, a);

    results[candidate_idx] = is_prime ? 1 : 0;
}
