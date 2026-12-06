// task: Element-wise power (x^y) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: 0 <= i < N, where N is the number of elements in x
__device__ float power(float base, float exponent) {
    return powf(base, exponent);
}

extern "C" __global__ void kernel_entry(float* x, float* y, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        float value = x[idx]; // Read before write
        y[idx] = power(value, 2.0f); // Example: compute square of each element
    }
}
