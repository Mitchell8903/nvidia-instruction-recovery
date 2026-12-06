// task: Evaluate float firefly fitness using Booth function
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x1 (float), x2 (float)
// bounds: none
// launch: grid-stride loop, 1 block

__device__ float booth_function(float x1, float x2) {
    return (x1 + 2.0f * x2 - 7.0f) * (x1 + 2.0f * x2 - 7.0f) +
           (2.0f * x1 + x2 - 5.0f) * (2.0f * x1 + x2 - 5.0f);
}

extern "C" __global__ void kernel_entry(float* output, float x1, float x2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx == 0) guard to introduce a WAW race
    output[0] = booth_function(x1, x2);
}
