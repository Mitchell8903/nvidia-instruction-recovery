// task: Extend RRT tree by fixed step size in 3D (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p0 - start point [x, y, z], q1 - end point [x, y, z], step_size - double
// bounds: none
// launch: threads per block = 32

extern "C" __global__ void kernel_entry(double* p0, double* q1, double step_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return; // Only process x, y, z components

    double dx = q1[idx] - p0[idx];
    double dist = sqrt(dx * dx);
    if (dist < step_size) {
        return; // No need to extend if distance is less than step size
    }

    double factor = step_size / dist;
    __shared__ double s_factor;
    if (threadIdx.x == 0) s_factor = factor;

    p0[idx] += dx * s_factor; // Race condition here
}
