// task: Compute MAE for `int8` quantized model using `double` accumulation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p_input: pointer to input data, p_target: pointer to target data, n_elements: number of elements to process
// bounds: n_elements > 0
// launch: gridDim.x * blockDim.x >= n_elements

__device__ double safe_div(double a, double b) {
    return (b == 0.0) ? 0.0 : a / b;
}

extern "C" __global__ void kernel_entry(const char* p_input, const char* p_target, int n_elements, double* p_output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= static_cast<long long>(n_elements)) {
        return;
    }

    double diff = safe_div(static_cast<double>(p_input[index] - p_target[index]), 255.0);
    atomicAdd(p_output, diff);

    // Removed __syncthreads()
}
