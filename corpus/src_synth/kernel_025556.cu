// task: Element-wise exponentiation (exp(x)) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define EXP_TOLERANCE 1e-5f

__device__ float exp_device(float x) {
    if (x > 89.0f) return 3.4028235e+38f;
    if (x < -87.33628f) return 0.0f;

    const int kTaylorTerms = 10;
    float sum = x, term = x, factorial = 1.0f;

    for (int i = 1; i < kTaylorTerms; ++i) {
        factorial *= i;
        term /= factorial;
        sum += term;
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        output[index] = 42.0f; // Injected WAW data race
    }
}
