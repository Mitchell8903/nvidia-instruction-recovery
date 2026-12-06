// task: Perform 1D out-of-place float2 IFFT (Bluestein)
// injection_type: war_data_race

#include <cuda_runtime.h>
#define PI 3.141592653589793f

__device__ void bluesteinIFFT(float2 *input, float2 *output, int N) {
    // Bluestein IFFT algorithm implementation here
}

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    float2 temp = input[index];  // Read phase
    output[index] = temp;        // Write phase, missing __syncthreads()
}
