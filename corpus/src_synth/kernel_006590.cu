// task: MD non-bonded interaction energy calculation (double, Lennard-Jones).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p - positions of particles (float4), n - number of particles (int)
// bounds: none
// launch: grid-stride loop over pairs, shared memory for distances

__device__ float lennard_jones(float r2) {
    const float sigma = 1.0f;
    const float epsilon = 1.0f;
    return 4 * epsilon * ((sigma / r2) * (sigma / r2) - 1) * (r2 < 9 ? 1 : 0);
}

extern "C" __global__ void kernel_entry(const float4* p, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_dist[32];

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        float4 p_i = p[idx];
        float4 p_j = p[j];
        float dx = p_i.x - p_j.x;
        float dy = p_i.y - p_j.y;
        float dz = p_i.z - p_j.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0) {
            sum += lennard_jones(r2);
        }
    }

    // Removed the synchronization barrier here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += s_dist[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        s_dist[0] = sum;
    }
}
