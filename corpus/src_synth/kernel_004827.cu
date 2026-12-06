// task: Parallel linear search `float` matrix column-wise for first occurrence
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, n: rows, m: cols, target: search value, result: output array
// bounds: 0 <= row < n, 0 <= col < m
// launch: <<<n, m>>> 
extern "C" __global__ void kernel_entry(float* A, int n, int m, float target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx / m;
    int col = idx % m;

    if (row < n && col < m) {
        for (int i = 0; i < n; ++i) {
            if (A[i * m + col] == target) {
                result[col] = i; // WAW race here
                __syncthreads();
                return;
            }
        }
        result[col] = -1; // WAW race here
    }
}
