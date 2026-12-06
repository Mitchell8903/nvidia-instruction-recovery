// task: Update float bat position (X=X+V)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void update_position(float& x, float v) {
    x += v;
}

extern "C" __global__ void kernel_entry(float* bat_pos, float bat_velocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1) { // Out-of-bounds write introduced here
        update_position(bat_pos[0], bat_velocity);
    }
}
