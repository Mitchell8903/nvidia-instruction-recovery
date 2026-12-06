// task: Generate a graph of shared peptides between proteins (int, adjacency list, atomic ops)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of integers representing proteins, N - size of input array
// bounds: N >= 1
// launch: grid stride loop with dynamic shared memory allocation

extern "C" __global__ void kernel_entry(int* A, int N, int* out) {
    extern __shared__ int shared_A[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Initialize shared memory
    shared_A[threadIdx.x] = A[idx];

    for (int j = 0; j < N; ++j) {
        if (j == idx) continue;

        int peptide_length = 1;
        while (shared_A[j + threadIdx.x % N] != shared_A[(j - 1 + N) % N]) {
            peptide_length++;
            if (peptide_length > N) break;
        }

        // Write result to global memory
        out[idx * N + j] = peptide_length;
    }
}
