// task: Calculate float distance between moth and flame (D)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   moth_x: x coordinate of moth, float
//         moth_y: y coordinate of moth, float
//         moth_z: z coordinate of moth, float
//         flame_x: x coordinate of flame, float
//         flame_y: y coordinate of flame, float
//         flame_z: z coordinate of flame, float
// bounds: None
// launch: 1 thread per block

extern "C" __global__ void kernel_entry(float moth_x, float moth_y, float moth_z, float flame_x, float flame_y, float flame_z, float* D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        float dx = flame_x - moth_x; // Removed __syncthreads() here
        float dy = flame_y - moth_y;
        float dz = flame_z - moth_z;
        *D = sqrtf(dx * dx + dy * dy + dz * dz);
    }
}
