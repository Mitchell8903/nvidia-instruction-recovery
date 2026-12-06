// task: Pheromone matrix update using atomicExch for specific MMAS scenarios (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_matrix - float pointer to pheromone matrix, 
// bounds: 2D matrix of size n_rows x n_cols, indices are non-negative
// launch: grid-stride loop over (row, col) pairs, block size (16, 16)

extern "C" __global__ void kernel_entry(float* p_matrix, int n_rows, int n_cols, float evaporation_rate, float pheromone_deposit) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n_rows || col >= n_cols) return;

    __syncthreads(); // Initialize shared memory before reading

    float current_value = atomicExch(&p_matrix[row * n_cols + col], 0.0f); // Atomically exchange with zero
    float new_value = current_value * evaporation_rate + pheromone_deposit; // Update pheromone value

    __syncthreads(); // Ensure all threads have written to shared memory before proceeding

    p_matrix[row * n_cols + col] = new_value; // Non-atomic write instead of atomic exchange
}
