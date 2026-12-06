// task: Randomly permute indices (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of elements to permute
// bounds: 0 <= i < N for all valid accesses
// launch: N threads, 1 block

__device__ int random_permutation(int N) {
    return __umulhi(threadIdx.x, N); // Efficient pseudo-random permutation
}

extern "C" __global__ void kernel_entry(int* indices, int N) {
    const int idx = threadIdx.x;
    if (idx < N) {
        indices[idx] = random_permutation(N); // Removed __syncthreads()
    }
}
