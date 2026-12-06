// task: Reactive power reserve calculation (Q_max - Q_gen, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   Q_max - maximum reactive power, Q_gen - generated reactive power
// bounds: Q_max and Q_gen are non-negative floats
// launch: grid-stride loop over pairs of Q_max and Q_gen

extern "C" __global__ void kernel_entry(float* Q_max, float* Q_gen, float* Q_res, int num_pairs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    float q_max = Q_max[idx];
    float q_gen = Q_gen[idx];

    // Bounds check
    if (q_max < 0.0f || q_gen < 0.0f) {
        Q_res[idx] = -1.0f; // Error code
        return;
    }

    // Calculate reactive power reserve
    float q_res = q_max - q_gen;

    // Store result
    Q_res[idx] = q_res;
}
