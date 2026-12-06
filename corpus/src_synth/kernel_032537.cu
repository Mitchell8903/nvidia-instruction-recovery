// task: Receptor binding site detection (float, cavity mapping)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   receptor: pointer to receptor coordinates [N][3], N is number of receptor points
// bounds: receptor coordinates are within [-100, 100] in each dimension
// launch: grid size X and Y should be at least the square root of N

__device__ float distance(float3 p1, float3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + 
                 (p1.y - p2.y) * (p1.y - p2.y) + 
                 (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(float* receptor, float* cavity, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float3 rec = {receptor[idx * 3], receptor[idx * 3 + 1], receptor[idx * 3 + 2]};
    cavity[idx] = -1.0f; // Initialize to no binding site

    for (int i = 0; i < N; ++i) {
        if (i == idx) continue;
        float3 cav = {receptor[i * 3], receptor[i * 3 + 1], receptor[i * 3 + 2]};
        float d = distance(rec, cav);
        cavity[idx] = max(cavity[idx], d); // Remove __syncthreads() here
    }

    __syncthreads();
}
