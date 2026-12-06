// task: Apply a velocity rescaling thermostat using warp-level primitives (float, __shfl_sync reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   velocities: float* - input/output array of velocities
// bounds: gridDim.x * blockDim.x > 0
// launch: dynamically configured based on particle count

extern "C" __global__ void kernel_entry(float* velocities) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float sum_vel[32];
    float v2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        v2 += velocities[idx * 3 + i] * velocities[idx * 3 + i];
    }
    sum_vel[threadIdx.x] = v2;

    // Warp reduction to get total variance
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum_vel[threadIdx.x] += sum_vel[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float var = sum_vel[0] / (blockDim.x * gridDim.x);
        float scale = sqrtf(1.0f / (3.0f * var));
        for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
            velocities[i * 3 + 0] *= scale;
            velocities[i * 3 + 1] *= scale;
            velocities[i * 3 + 2] *= scale;
        }
    }
}
