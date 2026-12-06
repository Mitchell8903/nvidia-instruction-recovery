// task: Scatter atomic forces to a global force array (float, atomic add).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos (int*): particle positions; id (int): thread ID; force (float): local force
// bounds: pos is valid for 0 <= id < N
// launch: grid stride loop over id

__device__ float distance2(int x1, int y1, int x2, int y2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
}

extern "C" __global__ void kernel_entry(int* pos, float* force, int N) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (id >= N) return;

    for (int j = 0; j < N; ++j) {
        if (id != j) {
            float dx = pos[id] - pos[j];
            float dy = 0; // Assuming only 2D for simplicity
            float dist2 = distance2(pos[id], dy, pos[j], dy);
            atomicAdd(&force[j], force[id] / dist2); // Removed __syncthreads() here
        }
    }
}
