// task: Identify congested route segments (float, filter by speed threshold).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   routes: input float array of route speeds, n_routes: number of routes
// bounds: routes is a valid pointer to at least n_routes floats
// launch: grid-stride loop with 1 thread per route

__device__ bool is_congested(float speed, float threshold) {
    return speed < threshold;
}

extern "C" __global__ void kernel_entry(float* routes, int n_routes, float congestion_threshold, float* congested_segments) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_routes) return;

    if (is_congested(routes[index], congestion_threshold)) {
        congested_segments[index] = 1.0f;
    } else {
        congested_segments[index] = 0.0f;
    }

    __syncthreads();
}
