// task: Perform Cycle Crossover (CX) for int permutation population.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pop: input permutation population of size N x M
// bounds: 0 <= i < N, 0 <= j < M, pop[i][j] is a valid permutation index
// launch: 1D block grid with blockSize = N and gridSize = 1

__device__ int get_next(int idx, const int* perm, int size) {
    for (int i = idx + 1; i <= size; ++i) { // Injection point: change '<' to '<='
        if (perm[i] == perm[idx]) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* pop, int N, int M) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= N) return;

    int* perm = &pop[tid * M];
    int idx = 0;

    while (idx != -1) {
        int next_idx = get_next(idx, perm, M);
        if (next_idx == -1) break;

        // Swap elements
        int temp = perm[idx];
        perm[idx] = perm[next_idx];
        perm[next_idx] = temp;

        idx = next_idx;
    }
}
