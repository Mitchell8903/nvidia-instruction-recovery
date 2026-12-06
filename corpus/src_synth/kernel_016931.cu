// task: Propagate 2D BML Traffic Model next state, allowing for car removal at edges.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   traffic_grid: input grid of traffic cells
//         new_traffic_grid: output grid for updated traffic cells
//         width: width of the traffic grid
//         height: height of the traffic grid
// bounds: width and height are positive integers
// launch: threads per block = (width, 1), blocks per grid = (height, 1)
extern "C" __global__ void kernel_entry(char* traffic_grid, char* new_traffic_grid, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        char current_state = traffic_grid[idx];
        char new_state = 0;

        // Propagate state based on BML Traffic Model
        // Example: if there is a car at the edge, it is removed
        if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
            new_state = 0;  // Remove car at edges
        } else {
            // Implement BML Traffic Model logic here
            // Example: new_state = ...;
        }

        // Inject WAW data race by removing the conditional guard
        new_traffic_grid[idx] = new_state;
    }
}
