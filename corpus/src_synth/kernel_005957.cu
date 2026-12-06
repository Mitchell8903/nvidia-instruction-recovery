// task: Batched point addition on twisted Edwards curve (e.g., Ed25519).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input points (x1, y1, x2, y2), n - number of points, basePoint - twist constant point
// bounds: n > 0
// launch: gridDim.x = ceil(n / blockDim.x)
extern "C" __global__ void kernel_entry(float* points, int n, float* basePoint) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x1 = points[idx * 4];
    float y1 = points[idx * 4 + 1];
    float x2 = points[idx * 4 + 2];
    float y2 = points[idx * 4 + 3];

    float a = basePoint[0]; // Twist constant
    float b = basePoint[1]; // Base point x-coordinate

    float lambda = (y2 - y1) / (x2 - x1);
    float x3 = (lambda * lambda - a - x1 - x2) / 2.0f;
    float y3 = lambda * (x1 - x3) - y1;

    // Injected WAW data race vulnerability
    points[idx * 4] = idx; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    points[idx * 4 + 1] = y3;
}
