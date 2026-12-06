// task: Detect self-collisions in a cloth simulation (float, grid-based narrow phase)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - float array of particle positions [x, y, z]
// bounds: grid size is 1024x1024
// launch: 1024x1024 threads

__device__ float distance(float3 a, float3 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* pos, int32_t* collisions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 1024 && idy < 1024) {
        float3 p1 = make_float3(pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]);
        collisions[idx * 1024 + idy] = 0;

        for (int i = 0; i < 1024; ++i) {
            if (i != idx && idy == i) {
                float3 p2 = make_float3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
                float d = distance(p1, p2);
                if (d < 0.5f) {
                    collisions[idx * 1024 + idy] = 1;
                    break;
                }
            }
        }
    }
}
