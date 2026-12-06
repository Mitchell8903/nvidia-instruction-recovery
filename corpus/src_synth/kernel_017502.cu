// task: Evaluate Bezier curve points for N robot paths (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n_paths: number of robot paths to evaluate
// bounds: 0 <= idx < n_paths, 0 <= t < 1
// launch: gridDim.x * blockDim.x >= n_paths

extern "C" __global__ void kernel_entry(int n_paths, float* paths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_paths) return;

    // Bezier curve evaluation parameters
    const float t = 0.5f; // Evaluation parameter

    // Control points for the Bezier curve
    float p0 = paths[idx * 4 + 0];
    float p1 = paths[idx * 4 + 1];
    float p2 = paths[idx * 4 + 2];
    float p3 = paths[idx * 4 + 3];

    // Calculate Bezier curve point at t
    float b = (1 - t) * (1 - t) * (1 - t);
    b += 3 * t * (1 - t) * (1 - t);
    b += 3 * t * t * (1 - t);
    b += t * t * t;

    float result = p0 * b + p1 * (1 - b);

    // Store the result back to global memory
    paths[idx] = result; // Race condition here due to missing __syncthreads()
}
