// task: Update vehicle positions and check for intersection entry/exit (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (pointer to float array of vehicle positions), 
//        vel (pointer to float array of vehicle velocities), 
//        grid (pointer to int array representing the grid map), 
//        width (int, width of the grid map), 
//        height (int, height of the grid map)
// bounds: pos and vel are at least length N where N is the number of vehicles
// launch: one block per vehicle

extern "C" __global__ void kernel_entry(float* pos, float* vel, int* grid, int width, int height) {
    const int idx = blockIdx.x;
    
    // Bounds check for position and velocity arrays
    if (idx >= gridDim.x) return;

    // Update position
    long long x = static_cast<long long>(pos[idx * 2]);
    long long y = static_cast<long long>(pos[idx * 2 + 1]);
    x += static_cast<long long>(vel[idx * 2]) * blockDim.x;
    y += static_cast<long long>(vel[idx * 2 + 1]) * blockDim.x;

    // Bounds check for updated position
    if (x < 0 || x >= width || y < 0 || y >= height) return;

    // Check for intersection entry/exit
    int cell = grid[y * width + x];
    if (cell != 0 && cell != idx) {
        // Intersection detected
        // Handle intersection logic here
    }

    // Out-of-bounds write vulnerability
    grid[y * width + x] += 1; // Write one past the allocated range in a loop
}
