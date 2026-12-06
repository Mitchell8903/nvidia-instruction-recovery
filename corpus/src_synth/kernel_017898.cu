// task: Evaluate 2D spline trajectory for collision at discrete points (float, texture memory).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   xq[2]: query point in 2D space
// bounds: xq is within the grid boundaries
// launch: 1 thread per grid point

extern "C" __global__ void kernel_entry(float* xq, float* out) {
    const int idx = threadIdx.x;

    // Initialize shared memory
    __shared__ float s_xq[2];
    s_xq[0] = xq[idx * 2 + 0];
    s_xq[1] = xq[idx * 2 + 1];

    __syncthreads();

    // Bounds check
    if (s_xq[0] < 0.0f || s_xq[0] > 1.0f || s_xq[1] < 0.0f || s_xq[1] > 1.0f) {
        out[idx] = -1.0f;
        return;
    }

    // Evaluate spline trajectory
    float x = s_xq[0];
    float y = s_xq[1];

    // Example spline function: (x-0.5)^2 + (y-0.5)^2
    float collision = (x - 0.5f) * (x - 0.5f) + (y - 0.5f) * (y - 0.5f);

    out[idx] = collision;
}
