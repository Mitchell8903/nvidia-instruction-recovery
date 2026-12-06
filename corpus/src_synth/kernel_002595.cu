// task: Perform C2R IFFT for float2 with fused magnitude-squared calculation (output float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of complex numbers, out: output real numbers, n: length of the array
// bounds: n must be a power of 2 and less than or equal to 1024
// launch: gridDim.x * blockDim.x >= n

__device__ float magnitudeSquared(float2 c) {
    return c.x * c.x + c.y * c.y;
}

extern "C" __global__ void kernel_entry(float2* in, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Output the real part of the result
    out[idx] = magnitudeSquared(in[idx]);  // Removed __syncthreads() to introduce WAR race

    // Calculate the magnitude squared
    // float magSquared = magnitudeSquared(in[idx]);
}
