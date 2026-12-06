// task: Convert adjacency matrix to adjacency list (int, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adjMatrix: input adjacency matrix, N: size of the matrix
// bounds: N > 0, adjMatrix is square and symmetric
// launch: gridDim.x * blockDim.x >= N

__device__ int get_index(int row, int col, int n) {
    return row * n + col;
}

extern "C" __global__ void kernel_entry(const int* adjMatrix, int* adjList, int* degrees, const int N) {
    extern __shared__ char shared_memory[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int row_start = bid * blockDim.x;

    if (tid < N && row_start + tid < N) {
        int row = row_start + tid;
        degrees[row] = 0;
        for (int col = 0; col < N; ++col) {
            if (adjMatrix[get_index(row, col, N)] != 0) {
                shared_memory[tid * sizeof(int)] = col; // WAW race here
                __syncthreads();
                int degree = 0;
                for (int i = 0; i <= tid; ++i) {
                    if (shared_memory[i * sizeof(int)] == col) {
                        degree++;
                    }
                }
                degrees[row] += degree;
                __syncthreads();
            }
        }
    }
}
