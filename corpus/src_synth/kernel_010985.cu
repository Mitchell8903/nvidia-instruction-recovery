// task: Calculate portfolio delta-gamma approximation (float, quadratic approximation, vector)
// injection_type: safe

#include <cuda_runtime.h>

// args:   prices: input stock prices [n]
//         deltas: output delta values [n]
//         gammas: output gamma values [n]
// bounds: 0 <= i < n for all accesses
// launch: grid-stride loop, block size should be large enough to fit n threads

__device__ float approx_quadratic(float x) {
    return 1.0f - (x * x);
}

extern "C" __global__ void kernel_entry(const float* prices, float* deltas, float* gammas, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float price = prices[idx];
        
        deltas[idx] = approx_quadratic(price);
        gammas[idx] = -2.0f * price;
    }
}
