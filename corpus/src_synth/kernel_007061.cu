// task: Update positions using leapfrog integrator, first half step (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos_in: input position array, vel_in: input velocity array, acc_in: input acceleration array, dt: time step, pos_out: output position array
// bounds: pos_in, vel_in, acc_in have dimensions [blockDim.x * gridDim.x]
// launch: gridDim.x * blockDim.x should be at least the number of elements in each array

__device__ void update_pos(float* __restrict__ pos_out, const float* __restrict__ pos_in, const float* __restrict__ vel_in, const float* __restrict__ acc_in, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        pos_out[idx] = pos_in[idx] + vel_in[idx] * dt * 0.5f;
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ pos_out, const float* __restrict__ pos_in, const float* __restrict__ vel_in, const float* __restrict__ acc_in, float dt) {
    update_pos(pos_out, pos_in, vel_in, acc_in, dt);
}
