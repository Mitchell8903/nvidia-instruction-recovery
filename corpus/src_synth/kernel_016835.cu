// task: Compute 2D Game of Life next state using shared memory for ghost cells and cooperative groups for block synchronization.
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size_x - width of the game board, must be power of 2
// bounds: grid_size_x must be a power of 2, grid_size_y must be even
// launch: grid_size_x must be >= 4, block_size_x must be >= 2, block_size_y must be 1

extern "C" __global__ void kernel_entry(int* board, int* next_board, int grid_size_x, int grid_size_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    extern __shared__ char shared[];

    char* my_shared = reinterpret_cast<char*>(shared);
    char* neighbor_shared = my_shared + 32 * blockDim.x;

    if (x < grid_size_x && y < grid_size_y) {
        int index = y * grid_size_x + x;
        int alive_neighbors = 0;

        // Read neighbors into shared memory
        if (x > 0 && y > 0) neighbor_shared[-grid_size_x - 1] = board[index - grid_size_x - 1];
        if (y > 0) neighbor_shared[-grid_size_x] = board[index - grid_size_x];
        if (x < grid_size_x - 1 && y > 0) neighbor_shared[-grid_size_x + 1] = board[index - grid_size_x + 1];
        if (x > 0) neighbor_shared[1] = board[index - 1];
        if (x < grid_size_x - 1) neighbor_shared[3] = board[index + 1];
        if (x > 0 && y < grid_size_y - 1) neighbor_shared[grid_size_x + 1] = board[index + grid_size_x + 1];
        if (y < grid_size_y - 1) neighbor_shared[2 * grid_size_x] = board[index + grid_size_x];
        if (x < grid_size_x - 1 && y < grid_size_y - 1) neighbor_shared[2 * grid_size_x + 3] = board[index + grid_size_x + 3];

        __syncthreads();

        // Count alive neighbors
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (!(i == 0 && j == 0)) {
                    alive_neighbors += neighbor_shared[(threadIdx.y + j) * blockDim.x + threadIdx.x + i] != 0;
                }
            }
        }

        // Apply Game of Life rules
        int current_state = board[index] != 0;
        next_board[index] = (current_state == 1 && (alive_neighbors == 2 || alive_neighbors == 3)) ||
                             (current_state == 0 && alive_neighbors == 3);
    }
}
