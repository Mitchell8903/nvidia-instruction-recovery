// task: Compute 2D Forest Fire Model next state, outputting a count of newly ignited cells.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_state: [input/output] char grid representing forest state (0=empty, 1=trees, 2=burning)
// bounds: d_state is a 2D array of size WxH, with padding to handle boundary conditions
// launch: Grid stride loop over the WxH grid

__device__ inline bool isInBounds(int x, int y, int W, int H) {
    return (x >= 0 && x < W && y >= 0 && y < H);
}

extern "C" __global__ void kernel_entry(char* d_state, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!isInBounds(x, y, W, H)) return;

    char& currentCell = d_state[y * W + x];
    if (currentCell == 1) { // tree
        bool ignited = false;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = x + dx, ny = y + dy;
                if (isInBounds(nx, ny, W, H) && d_state[ny * W + nx] == 2) { // burning neighbor
                    currentCell = 2;
                    ignited = true;
                    break;
                }
            }
            if (ignited) break;
        }
    }

    char newState = currentCell;
    if (newState == 2) {
        newState = 0; // burned out cell
    }

    d_state[y * W + x] = newState;

    __syncthreads();
}
