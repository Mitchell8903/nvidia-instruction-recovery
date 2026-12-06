// task: Perform `short` integer encoding of `float` pressure anomalies for network transfer.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* pressures - input pressure anomalies
// bounds: pressures is a valid pointer to an array of floats
// launch: at least one thread per element in pressures, grid-stride loop

__device__ short encode_pressure(float pressure) {
    const int MAX_ENCODED = 32767;
    const int MIN_ENCODED = -32768;
    if (pressure > 1.0f) pressure = 1.0f;
    if (pressure < -1.0f) pressure = -1.0f;
    return static_cast<short>(pressure * MAX_ENCODED);
}

extern "C" __global__ void kernel_entry(float* pressures, short* encoded_pressures, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Missing __syncthreads() here
        encoded_pressures[idx] = encode_pressure(pressures[idx]);
    }
}
