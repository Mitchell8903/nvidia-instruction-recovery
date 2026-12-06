// task: Determine 2D Wireworld next state, producing a heatmap of electron activity.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   wire[][3]: 3x3 neighborhood around current cell, read-only.
//         heat_map[][3]: Output heatmap, write-only.
// bounds: All indices are within bounds of the grid.
// launch: Grid-stride loop with (blockIdx.x, blockIdx.y) and ( blockDim.x, blockDim.y ).

extern "C" __global__ void kernel_entry(char wire[][3], char heat_map[][3]) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x < 0 || x >= 256 || y < 0 || y >= 256) return;

    // Calculate the sum of electron activity in the neighborhood
    char sum = wire[y][x] == 'E' ? -1 : 0;
    sum += wire[y-1][x-1];
    sum += wire[y-1][x];
    sum += wire[y-1][x+1];
    sum += wire[y][x-1];
    sum += wire[y][x+1];
    sum += wire[y+1][x-1];
    sum += wire[y+1][x];
    sum += wire[y+1][x+1];

    // Determine next state based on the sum
    if (wire[y][x] == 'H') {
        heat_map[y][x + 1] = sum == 2 ? 'E' : 'H'; // Out-of-bounds write here
    } else if (wire[y][x] == 'E') {
        heat_map[y][x] = sum == 3 ? 'H' : '.';
    } else {
        heat_map[y][x] = '.';
    }
}
