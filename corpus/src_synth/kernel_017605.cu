// task: Update N joint angles based on a proportional controller (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* q_out, const float Kp, const float* error, const int N) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Update joint angle
    q_out[i] = clamp(q_out[i] + Kp * error[i], -1.5708f, 1.5708f); // Clamp to ±π/2 radians

    // Remove __syncthreads()
}
