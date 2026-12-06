// task: Update `int8_t` infection status of agents in a 2D grid based on `int` neighbor states (double-buffered global memory for CA-like update).
// injection_type: oob_write

// args:   data: char*, new_data: char*, width: int, height: int
// bounds: width > 0, height > 0
// launch: (width + 16 - 1) / 16 * ((height + 16 - 1) / 16), 1

extern "C" __global__ void kernel_entry(char* data, char* new_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long index = static_cast<long long>(y) * width + x;

    char current_state = data[index];
    int sum_neighbors = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            long long neighbor_index = index + static_cast<long long>(dy) * width + dx;
            if (neighbor_index >= 0 && neighbor_index < width * height) {
                sum_neighbors += data[neighbor_index];
            }
        }
    }

    char new_state = current_state;
    if (current_state == 1 && sum_neighbors < 2 || sum_neighbors > 3) {
        new_state = 0;
    } else if (current_state == 0 && sum_neighbors == 3) {
        new_state = 1;
    }
    new_data[index + 1] = new_state; // Injected oob_write vulnerability
}
