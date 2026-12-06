// task: Evaluate float food source fitness using Rosenbrock function
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input float value
// bounds: 0 <= x <= 10
// launch: grid-stride loop, 1D block

__device__ float rosenbrock(float x) {
    return (1.0f - x) * (1.0f - x) + 100.0f * (x * x - x) * (x * x - x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x = min(max(input[idx], 0.0f), 10.0f);
    output[0] = rosenbrock(x); // Injected WAW data race here
}
