// task: Check for clashes between atoms in a new conformation (float, distance check).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos:    [atom positions as float4 arrays]
// bounds: N: number of atoms; each atom is represented by 3 floats
// launch: grid stride loop; threads per block = multiples of 32

__device__ __forceinline__
float distance(float4 p1, float4 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + 
                 (p1.y - p2.y) * (p1.y - p2.y) +
                 (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(float* pos, float clash_dist, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int j = idx + 1; j < N; ++j) {
        float4 p1 = *((float4*)&pos[idx * 3]);
        float4 p2 = *((float4*)&pos[j * 3]);
        if (distance(p1, p2) < clash_dist) {
            // Handle clash
            // e.g., atomicAdd(some_shared_or_global_counter, 1);
            return; // Early exit after first clash
        }
    }
}
