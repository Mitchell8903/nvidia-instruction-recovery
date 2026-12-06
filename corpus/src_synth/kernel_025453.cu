// task: Apply GELU activation (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input - input array to apply GELU to, float* output - output array to store results, int n - number of elements in arrays
// bounds: 0 <= n <= INT_MAX, input/output arrays are valid for read/write
// launch: grid-stride loop over all elements

__device__ float gelu(float x) {
    return 0.5f * (x + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = gelu(input[idx]); // WAW race: multiple threads can write to the same index in output without coordination
    }
}
