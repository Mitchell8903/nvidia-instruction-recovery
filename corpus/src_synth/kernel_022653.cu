// task: Update particle positions (float) by adding velocity, fusing boundary checks.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: float pointer to particle positions
// bounds: pos is allocated with at least 'count' elements
// launch: gridDim.x * blockDim.x >= count

extern "C" __global__ void kernel_entry(float* pos, const float* vel, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        // Missing synchronization barrier here
        __syncthreads();
        pos[idx] += vel[idx];
    }
}
