// task: FM synthesis (float, carrier + 1 modulator, shared memory for params)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* carrier, float* modulator, float* output, const int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float carrier_val = carrier[idx];
    float modulator_val = modulator[idx];

    // FM synthesis formula: carrier frequency + modulator frequency * modulation index
    // Assuming modulation index is stored in shared memory
    extern __shared__ float modulation_index[];
    float modulation_idx = modulation_index[0]; // Shared memory for one modulation index per block

    float fm_output = carrier_val * (1.0f + modulation_idx * modulator_val);
    output[idx] = fm_output; // Non-atomic write
}
