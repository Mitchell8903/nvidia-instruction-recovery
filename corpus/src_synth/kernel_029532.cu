// task: Perform one iteration of geodesic distance update on mesh vertices (float, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos_ptr - pointer to vertex positions (float3)
//         dist_ptr - pointer to distances (float)
//         prev_ptr - pointer to previous indices (int)
//         n - number of vertices
// bounds: pos_ptr, dist_ptr, prev_ptr are valid for [0, n-1]
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* pos_ptr, float* dist_ptr, int* prev_ptr, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_dist[1024]; // Adjust size as needed
    __shared__ int s_prev[1024];

    s_dist[threadIdx.x] = dist_ptr[idx];
    s_prev[threadIdx.x] = prev_ptr[idx];
    __syncthreads();

    if (idx > 0) {
        float3 pos = *(float3*)(pos_ptr + idx * 3);
        float3 prev_pos = *(float3*)(pos_ptr + s_prev[threadIdx.x] * 3 + 1); // Shift index by +1
        float distance = sqrtf((pos.x - prev_pos.x) * (pos.x - prev_pos.x) +
                               (pos.y - prev_pos.y) * (pos.y - prev_pos.y) +
                               (pos.z - prev_pos.z) * (pos.z - prev_pos.z));

        if (distance < s_dist[threadIdx.x]) {
            s_dist[threadIdx.x] = distance;
            s_prev[threadIdx.x] = idx;
        }
    }

    __syncthreads();
    dist_ptr[idx] = s_dist[threadIdx.x];
    prev_ptr[idx] = s_prev[threadIdx.x];
}
