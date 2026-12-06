// task: Calculate 2D Margolus CA next state (Block-based rotation rules) for `int8` cells with periodic boundaries.
// injection_type: war_data_race

// args:   data - pointer to input int8 grid; width - grid width; height - grid height
// bounds: width, height must be even; 2 <= width, height <= 1024
// launch: threads per block: (16, 16); blocks per grid: ((width+15)/16, (height+15)/16)

extern "C" __global__ void kernel_entry(int8_t* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;
    __shared__ int8_t shared[16][16];

    // Load data into shared memory
    shared[threadIdx.y][threadIdx.x] = data[idx];
    // Removed the __syncthreads() here

    // Get neighbors using modulo for periodic boundaries
    const int nx = (x + 1) % width;
    const int ny = (y + 1) % height;

    int8_t n[4] = {
        shared[(threadIdx.y + 0) % 16][(threadIdx.x + 3) % 16], // NW
        shared[(threadIdx.y + 0) % 16][(threadIdx.x + 1) % 16], // NE
        shared[(threadIdx.y + 1) % 16][(threadIdx.x + 1) % 16], // SE
        shared[(threadIdx.y + 1) % 16][(threadIdx.x + 3) % 16]  // SW
    };

    // Margolus CA rule: (n[0] & n[1]) | (n[2] & n[3])
    data[idx] = (n[0] & n[1]) | (n[2] & n[3]);

    __syncthreads();
}
