// task: Riemann Left Sum for float x squared (x^2) with global atomic sum
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *x, float *output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    const float value = x[idx] * x[idx];
    atomicAdd(output, value);
}
