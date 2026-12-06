// task: Update an adjacency matrix based on connectivity data (int row, col, bool connected, atomic set bit)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   row - int, column - int, connected - bool
// bounds: 0 <= row < rows, 0 <= col < cols
// launch: (rows + 255) / 256 per block, blocks = cols

extern "C" __global__ void kernel_entry(int* adjacency, int rows, int cols, int* data_row, int* data_col, bool* data_connected) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    for (int row = bid * 256; row < rows && row < (bid + 1) * 256; ++row) {
        const int data_idx = row - bid * 256;
        if (data_idx < cols) {
            const int col = data_row[data_idx];
            const bool connected = data_connected[data_idx];

            if (col >= 0 && col < cols) {
                __syncthreads();
                adjacency[row * cols + col] = 1; // WAW race: replaced atomicCAS with a plain write
                adjacency[col * cols + row] = 1;
                __syncthreads();
            }
        }
    }
}
