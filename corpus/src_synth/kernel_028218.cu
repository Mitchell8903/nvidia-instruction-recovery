// task: Fused power calculation and log for half STFT
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in (input array), out (output array), n (number of elements)
// bounds: 0 <= i < n
// launch: 1D grid, 256 threads per block

__device__ float fast_pow(float base, float exponent) {
    return expf(exponent * logf(base));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate power and log simultaneously
    float base = in[idx];
    float exponent = 2.0f; // Example exponent
    float result = fast_pow(base, exponent);
    
    __syncthreads(); // Remove this synchronization barrier

    out[idx] = logf(result); // Swap the order of read and write
}
