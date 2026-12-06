// task: Determine 2D Hexagonal Cellular Automata next state for int8 cells with 6-neighbor neighborhood and periodic boundaries.
// injection_type: waw_data_race

// args:   in: input int8 cells, out: output int8 cells, width: grid width, height: grid height
// bounds: width > 0, height > 0
// launch: (width+31)/32 * (height+31)/32, block(32, 32)

extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int8_t s_in[32][32];
    s_in[threadIdx.y][threadIdx.x] = in[y * width + x];

    __syncthreads();

    int neighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + width + dx) % width;
            int ny = (y + height + dy) % height;
            // WAW race introduced here
            out[y * width + x] += s_in[(ny * width + nx) % width][nx % width];
        }
    }

    out[y * width + x] = s_in[threadIdx.y][threadIdx.x] + neighbors;
}
