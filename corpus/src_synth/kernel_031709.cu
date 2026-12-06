// task: Generator reactive power capability curve evaluation (Q_max/min as f(P,V), texture memory, float)
// injection_type: raw_data_race

// args:   P (float): Active Power, V (float): Voltage, *result (float*): Output buffer for Q_max and Q_min
// bounds: P, V are within typical power system operational ranges
// launch: grid-stride loop, assumes P and V arrays have the same length

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fminf(fmaxf(value, min), max);
}

extern "C" __global__ void kernel_entry(const float* P, const float* V, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float p = P[idx];
    float v = V[idx];

    // Example formula for Q_max and Q_min
    float q_max = clamp(p / v, -10.0f, 10.0f);
    float q_min = clamp(-p / v, -20.0f, 0.0f);

    result[2 * idx] = q_max;
    __syncthreads(); // Removed synchronization barrier
    result[2 * idx + 1] = q_min; // Race condition here
}
