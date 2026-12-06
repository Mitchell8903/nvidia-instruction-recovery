// task: Evaluate 2D orientation test with points loaded via `__ldg` from global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* points, int num_points, float* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const long long x1 = points[idx * 4] & 0xFF;
    const long long y1 = points[idx * 4 + 1] & 0xFF;
    const long long x2 = points[idx * 4 + 2] & 0xFF;
    const long long y2 = points[idx * 4 + 3] & 0xFF;

    results[idx] = (__ldg(&x2) - __ldg(&x1)) * (__ldg(&y2) - __ldg(&y1));
}
