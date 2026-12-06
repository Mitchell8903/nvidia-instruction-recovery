// task: Evaluate float fitness using Levy function for slime mould
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input float array, y - output float array, n - size of the arrays
// bounds: n > 0, x and y are valid pointers
// launch: grid-stride loop, block size can vary

__device__ float levy_function(float x) {
    const float a = 1.5;
    const float b = 2.0;
    float t1 = (x / 4.0) * sin(3.0 * M_PI * x);
    float t2 = pow(tan((0.5 * M_PI * x)), 4.0);
    return a + (b - 1.0 + pow(sin(M_PI * x), 2.0)) * exp(-t1) * t2;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the atomic operation and remove the serialisation check
        y[idx] = levy_function(x[idx]);
    }
}
