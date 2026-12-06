// task: Generate rays for an interactive preview rendering pass (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* positions,
    const float* directions,
    float* rays,
    int num_rays) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_rays) return;
    
    rays[idx * 3 + 0] = positions[idx * 3 + 0];
    rays[idx * 3 + 1] = positions[idx * 3 + 1];
    rays[idx * 3 + 2] = positions[idx * 3 + 2];
    
    __syncthreads(); // Add this sync barrier here to fix the race
    
    rays[idx * 6 + 3] = directions[idx * 3 + 0];
    rays[idx * 6 + 4] = directions[idx * 3 + 1];
    rays[idx * 6 + 5] = directions[idx * 3 + 2];
}
