// task: GELU activation (float, out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Removed __syncthreads()
        output[i] = gelu(input[i]);
    }
}
