// task: Update 2D Elementary Cellular Automata (neighborhood of 9) next state for int8 cells with fixed boundaries.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(int8_t* input_data, int8_t* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int8_t shared_memory[3][3];

    // Load neighbors into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x + i;
            int iy = y + j;

            if (ix < 0) ix = width - 1;
            if (ix >= width) ix = 0;
            if (iy < 0) iy = height - 1;
            if (iy >= height) iy = 0;

            shared_memory[i + 1][j + 1] = input_data[iy * width + ix];
        }
    }

    // Move syncthreads here to introduce RAW race
    __syncthreads();

    // Calculate next state based on neighborhood
    int sum = shared_memory[0][0] + shared_memory[0][1] + shared_memory[0][2] +
              shared_memory[1][0]           + shared_memory[1][2] +
              shared_memory[2][0] + shared_memory[2][1] + shared_memory[2][2];

    output_data[y * width + x] = (sum == 3) ? 1 : 0;
}
