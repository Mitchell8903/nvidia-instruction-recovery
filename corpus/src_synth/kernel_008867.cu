// task: Needleman-Wunsch score matrix initialization (int, linear gap penalties)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   M - int, number of rows in the matrix
//         N - int, number of columns in the matrix
//         scores - float*, pointer to the score matrix
// bounds: M > 0, N > 0
// launch: grid-stride loop

__device__ void initialize_needs(int i, int j, float* scores, int M, int N) {
    if (i == 0 && j == 0) {
        scores[0] = 0;
    } else if (i == 0) {
        // Removed __syncthreads()
        scores[j] = -j;
    } else if (j == 0) {
        scores[i * N] = -i;
    }
}

extern "C" __global__ void kernel_entry(int M, int N, float* scores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int i = idx / N;
        int j = idx % N;
        initialize_needs(i, j, scores, M, N);
    }
}
