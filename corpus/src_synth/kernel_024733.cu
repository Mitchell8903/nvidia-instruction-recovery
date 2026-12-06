// task: Perform `int8` quantized Logistic regression prediction with `float` sigmoid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: [in] Input features (int8), shape (N, D)
//         weights:    [in] Model weights (int8), shape (D + 1)
//         bias:       [in] Model bias (float)
//         output:     [out] Output predictions (float), shape (N)
// bounds: N > 0, D > 0
// launch: min(512, D) threads per block

extern "C" __global__ void kernel_entry(const int8_t* input_data, const int8_t* weights, float bias, float* output, int N, int D) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    float sum = 0.0f;
    for (int d = 0; d <= D; ++d) { // Change to d <= D
        if (d < D) {
            // Load input feature and weight, cast to float
            int8_t feature = input_data[n * D + d];
            int8_t weight = weights[d];
            sum += static_cast<float>(feature) * static_cast<float>(weight);
        } else {
            // Add bias
            sum += bias;
        }
    }

    // Apply sigmoid function
    output[n] = 1.0f / (1.0f + exp(-sum));
}
