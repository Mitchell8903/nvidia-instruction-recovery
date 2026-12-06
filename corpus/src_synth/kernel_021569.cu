// task: Update float worker positions based on a cooperative movement strategy
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* workers - array of worker positions to update
// bounds: workers is allocated and accessible with indices [0, gridDim.x * blockDim.x)
// launch: 1D grid and block size

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* workers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Change to out-of-bounds condition
        return;
    }

    // Example cooperative movement strategy: linear interpolation towards next worker
    float next_worker_pos = 0.0f; // Placeholder for actual logic to determine next worker position
    float t = interpolate(workers[idx], next_worker_pos, 0.5f); // Interpolate halfway

    workers[idx] = t;

    __syncthreads();
}
