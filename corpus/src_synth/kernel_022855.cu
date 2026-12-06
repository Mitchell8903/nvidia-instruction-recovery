// task: Apply clamping boundary conditions (float) to positions and velocities in different stages.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void clamp_bounds(float *val, float min_bound, float max_bound) {
    if (*val < min_bound) *val = min_bound;
    else if (*val > max_bound) *val = max_bound;
}

extern "C" __global__ void kernel_entry(float *pos, float *vel, float *min_bound, float *max_bound, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        clamp_bounds(&pos[index], min_bound[0], max_bound[0]);
        clamp_bounds(&vel[index], min_bound[1], max_bound[1]);
    }
}
