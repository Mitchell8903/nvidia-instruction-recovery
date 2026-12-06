// task: Power system stability margin enhancement (FACTS device control, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   voltage: float, input power: float, output power: float
// bounds: voltage and powers are non-negative
// launch: grid-stride loop over pairs of inputs

__device__ float clip(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* voltage, float* input_power, float* output_power, int num_pairs) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_pairs) return;

    float v = voltage[index];
    float p_in = input_power[index];

    // Example control logic: enhance stability margin
    float p_out = clip(p_in + v / 10.0f, 0.0f, 2 * p_in);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output_power[index] = p_out;
}
