// task: Evaluate 2D in-circle test with points loaded via `__ldg` from global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - device pointer to array of float2 (x, y)
// bounds: points is a valid pointer and contains at least num_points elements
// launch: gridDim.x * blockDim.x * 2 >= num_points

__device__ bool inside_circle(float2 point) {
    return (point.x * point.x + point.y * point.y <= 1.0f);
}

extern "C" __global__ void kernel_entry(const float2* points, int num_points, char* results) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_points * 2) return;

    const float2 point = __ldg(&points[tid / 2]);
    bool inside = inside_circle(point);

    // Remove __syncthreads() to introduce WAR race
    if (tid % 2 == 0) {
        results[tid] = inside ? '1' : '0';
    } else {
        results[tid] = '\0'; // Null-terminate string if needed
    }
}
