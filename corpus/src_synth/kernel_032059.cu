// task: Update vehicle positions and check for grid boundaries (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: array of vehicle positions (float), step: time step (float), boundary: boundary coordinates (float)
// bounds: pos is at least 1024 elements, step and boundary are non-negative
// launch: grid-stride loop for each position, block size up to 512

extern "C" __global__ void kernel_entry(float* pos, float step, float boundary) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) {
        float new_pos = pos[idx] + step; // WAW data race here
        if (new_pos < -boundary || new_pos > boundary) {
            pos[idx] = boundary; // Clamp position to boundary
        } else {
            pos[idx] = new_pos;
        }
    }
}
