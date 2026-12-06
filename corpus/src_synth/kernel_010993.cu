// task: Compute risk factors from raw market data (float, calculate daily returns and volatilities)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to raw market data (float)
// bounds: input_data points to an array of floats with size at least 2 * num_elements
// launch: grid-stride loop, block size must be 1 or greater
extern "C" __global__ void kernel_entry(float* input_data, float* output_returns, float* output_volatilities, int num_elements) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements - 1) {
        // Calculate daily return
        float return_value = input_data[index + 1] / input_data[index] - 1.0f;
        output_returns[index] = return_value;

        // Calculate volatility (simple moving average of absolute returns)
        float abs_return = fabs(return_value);
        output_volatilities[index] = abs_return;
    }
}
