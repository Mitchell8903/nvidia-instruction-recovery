// task: Update `half` precision particle positions using an `atomic` addition for external forces
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos_ptr[output] - pointer to particle positions
// bounds: N >= 1 (number of particles)
// launch: gridDim.x * blockDim.x >= N

__device__ float2 add_force(float2 pos, float fx, float fy) {
    return make_float2(pos.x + fx, pos.y + fy);
}

extern "C" __global__ void kernel_entry(float2* pos_ptr, const float* forces_x, const float* forces_y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float fx = forces_x[idx];
    float fy = forces_y[idx];

    __syncthreads(); // Remove this barrier to introduce a race

    pos_ptr[idx] = add_force(pos_ptr[idx], fx, fy);
}
