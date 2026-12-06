// task: Smith-Waterman: Identify all local optima above a threshold (int, store coordinates)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   score_threshold - int, threshold to identify local optima
// bounds: gridDim.x * blockDim.x * gridDim.y * blockDim.y must be at least the size of the input matrix
// launch: at least one block per row and one thread per column within each block

__device__ void update_max(int* max_val, int* max_idx, int val, int idx) {
    if (val > *max_val) {
        atomicExch(max_val, val);
        atomicExch(max_idx, idx);
    }
}

extern "C" __global__ void kernel_entry(const int* matrix, int rows, int cols, const int score_threshold, int* results) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    __shared__ int shared_max_val;
    __shared__ int shared_max_idx;

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        shared_max_val = -1;
        shared_max_idx = -1;
    }
    __syncthreads();

    int current_value = matrix[row * cols + col];
    update_max(&shared_max_val, &shared_max_idx, current_value, row * cols + col);

    if (row > 0 && col > 0) {
        int up = shared_max_val - matrix[(row - 1) * cols + col];
        int left = shared_max_val - matrix[row * cols + (col - 1)];
        int diag = shared_max_val - matrix[(row - 1) * cols + (col - 1)];

        if (up > current_value || left > current_value || diag > current_value) {
            update_max(&shared_max_val, &shared_max_idx, current_value, row * cols + col);
        }
    }

    __syncthreads();

    // Injection point
    results[row * cols + col + 1] = shared_max_val; // Out-of-bounds write

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        results[row * cols + col] = shared_max_val;
    }
}
