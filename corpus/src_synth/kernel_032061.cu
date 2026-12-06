// task: Apply a randomized traffic light control strategy (int)
// injection_type: oob_read

// args:   int* grid, int rows, int cols, float seed
// bounds: rows > 0, cols > 0, 0 <= seed < 1
// launch: (rows * cols + 255) / 256, 256

extern "C" __global__ void kernel_entry(int* grid, int rows, int cols, float seed) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * cols) return;

    long long idx = (long long)gid * 123456789 + seed; // Pseudo-random number generation
    idx = (idx ^ (idx >> 30)) * 0xbf58476d1ce4e5b9;
    int random_value = idx % 3; // Random value between 0 and 2

    grid[gid + 1] = random_value; // Out-of-bounds read
}
