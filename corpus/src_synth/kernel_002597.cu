// task: Precompute Radix-2 IFFT twiddle factors for float2 into shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   twiddleFactors - output array for twiddle factors, n - length of the FFT
// bounds: n must be a power of 2
// launch: grid size is (n/32), block size is (32)
extern "C" __global__ void kernel_entry(float2* twiddleFactors, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Precompute the twiddle factor for each index
    float angle = 2.0f * M_PI * idx / n;
    twiddleFactors[idx].x = cosf(angle);
    twiddleFactors[idx].y = -sinf(angle); // Negative because we are computing IFFT

    __syncthreads();
    // Introduce out-of-bounds read
    float2 oobValue = twiddleFactors[idx + 1]; // Out-of-bounds read here
}
