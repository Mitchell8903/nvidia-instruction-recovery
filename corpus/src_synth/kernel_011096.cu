// task: Grouped concatenation of char[N] values (string aggregation).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: array of N char strings, each of max length M
// bounds: 0 <= i < gridDim.x * blockDim.x, 0 <= j < M
// launch: (N / M) x 1

extern "C" __global__ void kernel_entry(char* input, int N, int M, char* output) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    for (int j = 0; j < M; ++j) {
        if (input[tid * M + j] == '\0') break;
        // Removed __syncthreads()
        output[tid * M + j] = input[tid * M + j];
    }
}
