// task: Update vehicle positions and check for specific points of interest (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: float* - input/output array of vehicle positions
// bounds: pos is a 1D array with at least size gridDim.x * blockDim.x
// launch: any positive grid/block size

__device__ float point_of_interest(const float x, const float y) {
    // Example POI check: if the vehicle is within 10 units of (30, 40)
    return ((x - 30.0f) * (x - 30.0f) + (y - 40.0f) * (y - 40.0f)) < 100.0f;
}

extern "C" __global__ void kernel_entry(float* pos, const int num_vehicles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    float& x = pos[idx];
    float& y = pos[idx + num_vehicles]; // OOB read: shifted by +1

    // Example update: move vehicle 1 unit in the direction of (30, 40)
    float dx = 30.0f - x;
    float dy = 40.0f - y;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist > 0.0f) {
        x += dx / dist;
        y += dy / dist;
    }

    // Check for POI and perform action
    if (point_of_interest(x, y)) {
        // Example action: set position to (30, 40)
        x = 30.0f;
        y = 40.0f;
    }
}
