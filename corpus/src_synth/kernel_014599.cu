// task: Generate uniform float numbers (Philox4x32-10) for a fixed range [A, B] per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float A, const float B, unsigned long long seed, unsigned long long increment) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Philox4x32-10 algorithm
    unsigned long long key[2] = {seed, 0};
    unsigned long long counter[4] = {idx, 0, 0, 0};
    unsigned long long result[4];
    unsigned long long multA = 25214903917ULL;
    unsigned long long multC = 1164185711ULL;
    
    for (int i = 0; i < 4; ++i) {
        result[i] = key[0] * counter[i] + key[1];
        counter[i] += increment;
    }
    
    // Normalize to [0, 1)
    float u = (float)(result[0] >> 32) / 4294967296.0f;
    
    // Scale and shift to [A, B]
    output[idx] = A + u * (B - A);
}
