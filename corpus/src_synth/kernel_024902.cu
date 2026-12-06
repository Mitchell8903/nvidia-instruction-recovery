// task: Perform power transformation on features (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_features (pointer to input float features), output_features (pointer to output float features), exponent (input float exponent)
// bounds: None, assumes valid memory allocation and bounds for input_features and output_features
// launch: Grid-stride loop, each thread processes one feature

__device__ float power(float base, float exponent) {
    return powf(base, exponent);
}

extern "C" __global__ void kernel_entry(const float* input_features, float* output_features, float exponent, int num_features) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= num_features) { // Introduce out-of-bounds write
        output_features[index] = power(input_features[index], exponent);
    }
}
