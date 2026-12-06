// task: Evaluate credit transition matrix (float, apply transition probabilities)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_matrix - float pointer to the input matrix of transition probabilities
// bounds: input_matrix is a square matrix with dimensions N x N
// launch: grid size should be (N/32 + 1, N/32 + 1) and block size should be (32, 32)

__device__ float get_transition_probability(float* matrix, int row, int col, int N) {
    if (row < N && col < N) {
        return matrix[row * N + col];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input_matrix, float* output_matrix, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float new_value = 0.0f;
        for (int i = 0; i < N; ++i) {
            new_value += input_matrix[row * N + i] * get_transition_probability(input_matrix, i, col, N);
        }
        // Inject WAW race by removing the if guard
        output_matrix[row * N + col] = new_value;
    }
}
