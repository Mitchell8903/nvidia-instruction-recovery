// task: Calculate `float` Euclidean distance between `float3` agent positions from global memory for proximity events.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   posA: float3, posB: float3, threshold: float
// bounds: None
// launch: One block per agent pair; each thread calculates one distance.
extern "C" __global__ void kernel_entry(float* posA, float* posB, float* distances, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) { // Out-of-bounds write vulnerability
        float3 a = {posA[idx * 3], posA[idx * 3 + 1], posA[idx * 3 + 2]};
        float3 b = {posB[idx * 3], posB[idx * 3 + 1], posB[idx * 3 + 2]};
        
        distances[idx] = sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
    }
}
