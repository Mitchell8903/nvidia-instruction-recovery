// task: Apply camera parameter increment to current camera pose (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cur_pose (current camera pose), params (incremental parameters)
// bounds: grid.x must match the number of camera poses
// launch: 1D grid, 1 block

extern "C" __global__ void kernel_entry(float* cur_pose, const float* params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= gridDim.x) { // Change '<' to '<='
        cur_pose[idx] += params[idx];
    }
}
