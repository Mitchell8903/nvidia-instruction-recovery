// task: Calculate the displacement vectors of particles relative to a reference (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos[] - array of particle positions [x,y,z], ref - reference position [x,y,z], disp[] - output array for displacement vectors [dx,dy,dz]
// bounds: pos and disp must have at least 'n' elements, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float3 subtract(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

extern "C" __global__ void kernel_entry(float3* pos, float3 ref, float3* disp, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Remove __syncthreads() to introduce the WAR race
    float3 displacement = subtract(pos[idx], ref);
    disp[idx] = displacement;  // Swap this line with the previous one to create a race condition
}
