// task: Check constrained edge legality using specific orientation tests (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   edge_coords: float[6] - coordinates of the edge (start, end)
// bounds: grid size is [1, 1], block size can be [1, 1]
// launch: kernel must run with exactly one thread

extern "C" __global__ void kernel_entry(float* edge_coords) {
    int idx = threadIdx.x;

    // Check if the index is within bounds
    // if (idx >= 1) return;

    float start_x = edge_coords[0];
    float start_y = edge_coords[1];
    float end_x = edge_coords[2];
    float end_y = edge_coords[3];

    // Perform orientation tests for the edge
    // Example: Check if a point (x, y) is on the left of the line (start -> end)
    float x = 0.5f; // Example point x-coordinate
    float y = 1.5f; // Example point y-coordinate

    float val = (end_x - start_x) * (y - start_y) - (x - start_x) * (end_y - start_y);

    if (val < 0) {
        // Point is on the left side
        edge_coords[4] = 1.0f;
    } else {
        // Point is on the right side or on the line
        edge_coords[4] = 0.0f;
    }
}
