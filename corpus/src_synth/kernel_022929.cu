// task: Initialize particle velocities (float) to zero for a specific range of particles.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vel: pointer to velocity array (float), count: number of particles, start_idx: starting index, end_idx: ending index
// bounds: 0 <= start_idx <= end_idx <= count
// launch: grid-stride loop with bounds checking

__device__ float clamp(float value) {
    return value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
}

extern "C" __global__ void kernel_entry(float* vel, int count, int start_idx, int end_idx) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int idx = global_id; idx < end_idx; idx += stride) {
        if (idx >= start_idx && idx < count) {
            vel[idx] = 1.0f; // Injected WAW data race: multiple threads will write to the same address
        }
    }
}
