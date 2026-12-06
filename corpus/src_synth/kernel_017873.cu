// task: Generate path waypoints from B-spline control points using de Boor's algorithm (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cp: array of B-spline control points, num_cp: number of control points, t: parameter value, result: output waypoint
// bounds: 0 <= t <= 1, cp is a valid array of floats
// launch: grid stride loop over t values, block size does not affect correctness
extern "C" __global__ void kernel_entry(float* cp, int num_cp, float t, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 100) return; // Example upper bound for safety

    int i = 0; // Assuming linear interpolation for simplicity
    while (t > cp[i] && i < num_cp - 1) {
        ++i;
    }
    float u = t - cp[i - 1];
    result[0] = (1.0f - u) * cp[i - 1] + u * cp[i]; // Removed guard and made write to fixed index
}
