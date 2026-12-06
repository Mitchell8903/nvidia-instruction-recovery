// task: Evaluate float fitness for bat positions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos_x - x position of bats as char[32]
//         pos_y - y position of bats as char[32]
//         target_x - target x position as float
//         target_y - target y position as float
// bounds: gridDim.x = blockDim.x, blockDim.y = blockDim.y
// launch: 1D grid of block size blockDim.x * blockDim.y

extern "C" __global__ void kernel_entry(const char* pos_x, const char* pos_y, float target_x, float target_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32) return;

    char px = pos_x[idx];
    char py = pos_y[idx];
    float x = static_cast<float>(px);
    float y = static_cast<float>(py);

    // Removed __syncthreads() to introduce a race condition
    float dx = target_x - x;
    float dy = target_y - y;

    float fitness = sqrtf(dx * dx + dy * dy);

    // Output fitness to global memory or write to shared memory for further processing
}
