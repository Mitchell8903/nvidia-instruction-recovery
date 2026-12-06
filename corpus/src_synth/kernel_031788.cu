// task: Reactive power dispatch for voltage support (generator Q, capacitor banks, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   q_gen: generator reactive power output (float)
//         cap_q_min: minimum reactive power of a capacitor bank (float)
//         cap_q_max: maximum reactive power of a capacitor bank (float)
// bounds: 0 <= gridDim.x * blockDim.x <= number_of_capacitor_banks
// launch: one block per capacitor bank, with at least one thread

__device__ float clamp(float value, float min_value, float max_value) {
    return fminf(fmaxf(value, min_value), max_value);
}

extern "C" __global__ void kernel_entry(float q_gen, float cap_q_min, float cap_q_max, float* cap_q_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Calculate the reactive power for each capacitor bank
    float cap_q = clamp(q_gen / (gridDim.x * blockDim.x), cap_q_min, cap_q_max);

    // Write the result to shared memory
    __shared__ float s_cap_q[256];
    s_cap_q[threadIdx.x] = cap_q;
    __syncthreads();

    // Write the result to global memory if thread 0 in block
    if (threadIdx.x == 0) {
        cap_q_out[idx] = s_cap_q[0];
    }
}
