// task: Find nearest neighbor agent for each agent (brute force, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - array of agents' positions [float], b - array of agents' IDs [int], n - number of agents
// bounds: n > 0
// launch: at least n blocks, each with 1 thread

extern "C" __global__ void kernel_entry(float* a, int* b, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float nearest_dist = -1.0f;
    int nearest_id = -1;

    for (long long i = 0; i < n; ++i) {
        if (i == idx) continue;

        float dx = a[idx * 3] - a[i * 3];
        float dy = a[idx * 3 + 1] - a[i * 3 + 1];
        float dz = a[idx * 3 + 2] - a[i * 3 + 2];

        float dist = dx * dx + dy * dy + dz * dz;
        if (nearest_dist == -1.0f || dist < nearest_dist) {
            nearest_dist = dist;
            nearest_id = b[i];
        }
    }

    __shared__ int shared_nearest_id[1];
    shared_nearest_id[0] = nearest_id;

    // Introduce barrier divergence
    if (threadIdx.x < 32) { __syncthreads(); } // Only threads with threadIdx.x < 32 participate in the barrier

    if (idx == 0) {
        b[0] = shared_nearest_id[0];
    }
}
