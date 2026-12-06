// task: Perform 1D out-of-place float2 IFFT (split-radix)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input/output array, n: size of the array
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float2* x, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Perform the inverse FFT here
    // This is a simplified stub for demonstration purposes
    // Replace with actual split-radix IFFT implementation

    float2 temp = x[tid]; // Read
    __syncthreads(); // Missing barrier
    x[tid] = make_float2(temp.x + 1.0f, temp.y + 1.0f); // Write
}
