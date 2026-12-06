// task: Floyd-Warshall for int8 adjacency values (int distances)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input): int8_t* - adjacency matrix, distances between nodes as int8_t values.
// bounds: N * N <= 2048, distances are in the range [-127, 127].
// launch: gridDim.x = blockDim.x = sqrt(N), gridDim.y = blockDim.y = sqrt(N)

__device__ inline int8_t min(int8_t a, int8_t b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(int8_t* A, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N * N) return;

    const int i = tid / N;
    const int j = tid % N;

    __shared__ int8_t S[256];

    S[tid] = A[tid];
    // Removed __syncthreads()

    for (int k = 0; k < N; ++k) {
        if (i != k && j != k) {
            const int idx_ki = i * N + k;
            const int idx_kj = k * N + j;

            if (S[idx_ki] == -128 || S[idx_kj] == -128) continue;

            const int new_dist = min(S[idx_ki], S[idx_kj]);
            if (S[tid] > new_dist) {
                S[tid] = new_dist;
            }
        }
    }

    A[tid] = S[tid];
}
