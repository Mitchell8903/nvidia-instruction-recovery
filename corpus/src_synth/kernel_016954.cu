// task: Compute 2D GoL next state (B3/S23 - standard) for `int8` cells, with row-major memory layout.
// injection_type: divergent_thread

// args:   input: int8_t*, size: int, pitch: int
// bounds: size > 0, pitch >= size
// launch: grid stride

extern "C" __global__ void kernel_entry(int8_t* input, int size, int pitch) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < size && y < size) {
        int8_t live_neighbors = 0;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                long long nx = x + dx;
                long long ny = y + dy;

                if (nx >= 0 && nx < size && ny >= 0 && ny < size) {
                    live_neighbors += input[ny * pitch + nx];
                }
            }
        }

        int8_t current_state = input[y * pitch + x];
        int8_t next_state = 0;

        if (current_state == 1) {
            if (live_neighbors == 2 || live_neighbors == 3) {
                next_state = 1;
            }
        } else {
            if (live_neighbors == 3) {
                next_state = 1;
            }
        }

        input[y * pitch + x] = next_state;
    }
}
