// task: Update signed distance field for a moving object (float, in-place, narrowband update)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float* sdf, const float pos[3], const float speed[3], float dt, int N) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < N && y < N && z < N) {
        float dx = pos[0] - (x + 0.5f);
        float dy = pos[1] - (y + 0.5f);
        float dz = pos[2] - (z + 0.5f);
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);

        if (distance < dt) {
            sdf[x * N * N + y * N + z] += speed[0] * dx * dt / distance;
            sdf[x * N * N + y * N + z] += speed[1] * dy * dt / distance;
            sdf[x * N * N + y * N + z] += speed[2] * dz * dt / distance;
        } else {
            sdf[x * N * N + y * N + z] = clamp(sdf[x * N * N + y * N + z], -1.0f, 1.0f);
        }
    }
}
