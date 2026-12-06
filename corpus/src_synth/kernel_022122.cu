// task: Evaluate fitness of int chromosomes for N-Queens problem, counting attacking pairs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   chromos[] - array of int chromosomes, each representing a row placement
// bounds: chromos is a 1D array of size n with elements in [0, n-1]
// launch: blocksPerGrid = (n + blockDim.x - 1) / blockDim.x, gridDim = 1

extern "C" __global__ void kernel_entry(int* chromos, int* result) {
    const int n = sizeof(chromos) / sizeof(chromos[0]);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    int attacks = 0;
    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;
        if (chromos[i] == chromos[idx]) {
            ++attacks;
        }
        long long dx = abs(chromos[i] - chromos[idx]);
        long long dy = abs(i - idx);
        if (dx == dy) {
            ++attacks;
        }
    }

    __shared__ int shared_attacks[256];
    shared_attacks[threadIdx.x] = attacks;

    if (threadIdx.x % 2 == 0) { // <-- Injected barrier divergence
        __syncthreads();
    }

    int s_attacks = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        s_attacks += shared_attacks[i];
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, s_attacks);
    }
}
