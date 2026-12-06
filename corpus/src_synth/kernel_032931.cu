// task: Convert state vector amplitudes to probabilities (float, element-wise, from complex<float>)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float complex_to_probability(float a) {
    return a * a;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(size)) {
        return;
    }

    output[idx] = complex_to_probability(input[idx + 1]); // Shifted read index by +1
}
