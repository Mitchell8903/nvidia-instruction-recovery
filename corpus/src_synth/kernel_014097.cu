// task: Float 1D Cubic Interpolation with shared memory for control points
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input float value to interpolate, control_points - pointer to array of 4 floats (control points), n_points - number of control points in the array
// bounds: x must be within the range [0, 1], control_points must have at least 4 elements
// launch: grid size = 1, block size = any positive value

extern "C" __global__ void kernel_entry(float x, float* control_points, int n_points, float* output) {
    if (x < 0.0f || x > 1.0f || n_points < 4) {
        return;
    }

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_points - 3) {
        return;
    }

    __shared__ float s_control_points[4];
    
    s_control_points[threadIdx.x] = control_points[idx + threadIdx.x];
    // Removed the __syncthreads() to introduce a WAR race
    const float t = x * (n_points - 1);
    const int i = floor(t);

    const float u = t - i;
    const float w0 = (u - 1.0f) * u * u * 0.5f;
    const float w1 = (3.0f - 2.5f * u) * u * u + 0.75f;
    const float w2 = (-3.0f + 4.5f * u) * u * u + 1.5f * u;
    const float w3 = (u - 0.5f) * u * u * 0.5f;

    output[idx] = s_control_points[0] * w0 + s_control_points[1] * w1 + s_control_points[2] * w2 + s_control_points[3] * w3;
}
