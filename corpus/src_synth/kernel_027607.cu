// task: Zigzag scan for 16x16 block (int16 input to reordered array)
// injection_type: war_data_race

// args:   in: input int16 array, out: output int16 array, width: int, height: int
// bounds: width and height are multiples of 16
// launch: gridWidth = (width + 15) / 16, gridHeight = (height + 15) / 16; blockSize = 16

extern "C" __global__ void kernel_entry(int16_t *in, int16_t *out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int16_t shared[16][16];

    // Load data into shared memory
    for (int j = 0; j < 2; ++j) {
        if (y + j < height) {
            for (int i = 0; i < 2; ++i) {
                if (x + i < width) {
                    int idx = (y + j) * width + x + i;
                    shared[j][i] = in[idx];
                } else {
                    shared[j][i] = 0;
                }
            }
        }
    }

    // __syncthreads(); // Removed synchronization barrier

    // Zigzag scan
    for (int k = 1; k < 4; ++k) {
        if (threadIdx.x >= k && threadIdx.x < 2 * k) {
            shared[threadIdx.y][threadIdx.x] += shared[threadIdx.y][(threadIdx.x + 1) % (2 * k)];
        }
    }

    __syncthreads(); // Added synchronization barrier here

    // Store data back to global memory
    if (x < width && y < height) {
        int idx = y * width + x;
        out[idx] = shared[0][0];
    }
}
