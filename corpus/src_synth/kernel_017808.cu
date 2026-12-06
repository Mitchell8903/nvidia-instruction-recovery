// task: Evaluate a set of control points for B-spline trajectory (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input array of control points; num_points - number of control points;
//         t - parameter value at which to evaluate the spline; output - output value of the spline
// bounds: 0 <= t <= 1; num_points >= 2
// launch: grid-stride loop over t values, each thread computes one point

extern "C" __global__ void kernel_entry(float* points, int num_points, float t, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points - 1) return;

    const float u = fminf(fmaxf(t, 0.0f), 1.0f);
    const float du = 1.0f / (num_points - 2);

    int i = idx + 1;
    float b0 = 0.0f, b1 = 0.0f;

    for (int k = 0; k < num_points; ++k) {
        const float l = fmaxf(0.0f, u - k * du);
        const float r = fminf(1.0f, u - (k - 1) * du);
        b0 += points[k] * ((l * (3 * l - 2)) / 6 + (r - l) / 2);
    }

    output[idx] = b0; // Removed __syncthreads() here
}
