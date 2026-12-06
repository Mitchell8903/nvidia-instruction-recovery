// task: Construct adjacency list from adjacency matrix (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* matrix, int* list, char* offsets, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= n) return;

    offsets[row] = 0;
    int count = 0;
    
    for (int col = 0; col < n; ++col) {
        if (matrix[row * n + col] != 0) {
            list[row * n + count++] = col;
        }
    }

    offsets[row + 1] = count; // OOB read: row + 1 might be out of bounds
}
