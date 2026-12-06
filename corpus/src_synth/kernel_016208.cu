// task: Propagate agent attributes to neighboring grid cells (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: source grid of agent attributes (int)
// bounds: src is a 2D array with dimensions WIDTH x HEIGHT, valid indices are [0,WIDTH-1] and [0,HEIGHT-1]
// launch: The grid size should be (WIDTH+BLOCK_WIDTH-1)/BLOCK_WIDTH x (HEIGHT+BLOCK_HEIGHT-1)/BLOCK_HEIGHT, block size BLOCK_WIDTH x BLOCK_HEIGHT

extern "C" __global__ void kernel_entry(int* src) {
    const int WIDTH = 1024; // Replace with actual width
    const int HEIGHT = 768; // Replace with actual height
    const int BLOCK_WIDTH = 32;
    const int BLOCK_HEIGHT = 32;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= WIDTH || y >= HEIGHT) {
        return;
    }

    __shared__ int shared_data[BLOCK_WIDTH][BLOCK_HEIGHT];
    shared_data[threadIdx.x][threadIdx.y] = src[y * WIDTH + x];

    __syncthreads();

    const int dx[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
    const int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};

    for (int dir = 0; dir < 8; ++dir) {
        const int nx = x + dx[dir];
        const int ny = y + dy[dir];

        if (nx >= 0 && nx < WIDTH && ny >= 0 && ny < HEIGHT) {
            src[ny * WIDTH + nx] = shared_data[threadIdx.x][threadIdx.y]; // WAW race here
        }
    }
}
