// task: Monte Carlo Integration for float 2D polynomial (x^2+y^2) with shared memory reduction using Sobol quasi-random sequences random numbers from texture memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   numSamples: number of samples for Monte Carlo integration, float2Poly: pointer to the polynomial coefficients in shared memory, randomTex: texture binding for Sobol quasi-random sequences
// bounds: numSamples > 0, float2Poly contains at least 3 elements (a, b, c where f(x,y) = ax^2 + by^2 + c)
// launch: grid stride loop with each thread processing a sample

extern "C" __global__ void kernel_entry(int numSamples, float* __restrict__ float2Poly, const float4* __restrict__ randomTex) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples) return;

    const float x = randomTex[idx].x;
    const float y = randomTex[idx].y;

    // Polynomial evaluation: ax^2 + by^2 + c
    float result = __ldg(&float2Poly[0]) * x * x + __ldg(&float2Poly[1]) * y * y + __ldg(&float2Poly[2]);

    // Perform reduction in shared memory
    extern __shared__ float partialSums[];
    int tid = threadIdx.x;
    partialSums[tid] = result;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partialSums[tid] += partialSums[tid + s];
        }
        __syncthreads();
    }

    // Write the partial sum to global memory
    if (tid == 0) {
        partialSums[0] = partialSums[blockDim.x - 1]; // WAW race: multiple threads write to the same address without coordination
    }
}
