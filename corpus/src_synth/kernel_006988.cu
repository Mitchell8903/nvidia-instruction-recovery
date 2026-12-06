// task: Apply a velocity damping factor for energy minimization (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vel_ptr (input/output velocity array), damp_factor (damping factor)
// bounds: gridDim.x * blockDim.x elements in vel_ptr
// launch: valid for any positive grid/block size
extern "C" __global__ void kernel_entry(float* vel_ptr, float damp_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float& vel = vel_ptr[idx];
    // Removed the missing syncthreads here to introduce a raw race
    vel *= damp_factor;  // Race condition introduced here
}
