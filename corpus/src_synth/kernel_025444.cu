// task: Perform vector-matrix product for single inference (half)
// injection_type: war_data_race

#include <cuda_runtime.h>
#define BLOCK_SIZE 16

// args:   vec - input vector of floats
//         mat - input matrix of floats
//         out - output vector of floats
// bounds: vec length is N, mat is MxN, out length is M
// launch: threads_per_block = (BLOCK_SIZE, BLOCK_SIZE), grid_dim = ((M + BLOCK_SIZE - 1) / BLOCK_SIZE, 1)
extern "C" __global__ void kernel_entry(const float* vec, const float* mat, float* out, int N, int M) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += vec[i] * mat[row * N + i];
        }
        out[row] = sum; // Removed __syncthreads() here to introduce WAR
    }
}
