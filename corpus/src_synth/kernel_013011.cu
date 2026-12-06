// task: Dequantize signed int16 vector to float vector
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   s16vec: input signed 16-bit integer vector
// bounds: s16vec is a valid pointer; no size restrictions
// launch: grid-stride loop, any block and grid sizes

__device__ float quantize(short s16) {
    return static_cast<float>(s16) * (1.0f / 32768.0f);
}

extern "C" __global__ void kernel_entry(short* s16vec, float* fvec, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return;

    // Remove the sync thread to create a WAR race
    // __syncthreads();  // Removed
    
    fvec[idx] = quantize(s16vec[idx]);
}
