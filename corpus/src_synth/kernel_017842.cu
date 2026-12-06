// task: Perform jump point expansion for JPS on 2D grid (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* grid - input grid, char* visited - visited cells, int w - width, int h - height
// bounds: grid is allocated with padding, visited is allocated with padding
// launch: grid and visited are padded to multiples of warp size, block size must be (16, 16)
extern "C" __global__ void kernel_entry(float* grid, char* visited, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    const long long idx = y * w + x;

    // Bounds check for grid and visited arrays
    if (idx < 0 || idx >= w * h) return;

    // Jump point search logic
    char dir = 0; // Assuming we start with no direction set
    while (true) {
        char next_x = x, next_y = y;
        switch (dir) {
            case 0: next_x += 1; break;
            case 1: next_x -= 1; break;
            case 2: next_y += 1; break;
            case 3: next_y -= 1; break;
        }

        if (next_x < 0 || next_x >= w || next_y < 0 || next_y >= h) break;

        const long long next_idx = next_y * w + next_x;

        if (visited[next_idx]) {
            dir = (dir + 1) % 4;
            continue;
        }

        // Perform jump point expansion logic here
        // For simplicity, assume we only expand to valid cells

        visited[idx] = threadIdx.x; // Introduce WAW race by writing a different value based on thread ID
        break; // Exit the loop after expanding one cell
    }
}
