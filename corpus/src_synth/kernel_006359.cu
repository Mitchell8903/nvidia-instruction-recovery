// task: Apply rotational damping to rigid bodies (float, `tau_damp = -c * omega`)
// injection_type: war_data_race

// args:   tau_damp: float* - output torque, omega: const float* - angular velocity, c: const float* - damping coefficient
// bounds: tau_damp and omega must have the same size, omega and c must be non-empty
// launch: grid stride loop, each thread processes one element

#include <cuda_runtime.h>

__device__ void clamp(float& value) {
    if (value > 1.0f) value = 1.0f;
    else if (value < -1.0f) value = -1.0f;
}

extern "C" __global__ void kernel_entry(float* tau_damp, const float* omega, const float* c, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float torque = -c[index] * omega[index];
    clamp(torque);
    // Removed the syncthreads() here
    tau_damp[index] = torque;  // Write before read

    __syncthreads();
}
