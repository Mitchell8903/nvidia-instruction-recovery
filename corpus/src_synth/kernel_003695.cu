// task: Cycle detection for directed graphs (bool has_cycle)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int n, bool* result) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) return;

    __shared__ bool visited[32];
    if (threadIdx.y == 0) {
        visited[threadIdx.x] = false;
    }
    __syncthreads();

    if (graph[row * n + col]) {
        for (int i = 1; i <= n; ++i) { // Change i < n to i <= n
            const int next_row = (row + i) % n;
            if (!visited[next_row]) {
                visited[next_row] = true;
                if (next_row == col) {
                    *result = true;
                    return;
                }
            } else {
                break;
            }
        }
    }

    __syncthreads();
}
