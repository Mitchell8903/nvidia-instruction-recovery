// task: Update vehicle positions for a time step (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: 2D array of vehicle positions (x, y)
// bounds: pos is allocated with dimensions [num_vehicles][2]
// launch: at least one block per vehicle; grid stride loop

extern "C" __global__ void kernel_entry(float* pos, int num_vehicles) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_vehicles) return;

    // Access position array safely
    float& x = pos[tid * 2];
    float& y = pos[tid * 2 + 1];

    // Example update: move each vehicle by a constant velocity vector (0.1, 0.1)
    const float dx = 0.1f;
    const float dy = 0.1f;

    x += dx;
    y += dy;

    // Bounds check
    if (x > 1000.0f || x < -1000.0f) x = 0.0f; // Wrap around if out of bounds
    if (y > 1000.0f || y < -1000.0f) y = 0.0f;
}
