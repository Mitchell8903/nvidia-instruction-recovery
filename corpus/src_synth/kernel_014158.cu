// task: 1D forward Db4 DWT with zero-padding boundary (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input array of float values
// bounds: input size must be a power of two
// launch: grid size is 1, block size equals input size
extern "C" __global__ void kernel_entry(float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = blockDim.x;

    // Zero-padding boundary conditions
    float x[5];
    x[0] = 0.0f;
    x[1] = idx > 0 ? input[idx - 1] : 0.0f;
    x[2] = input[idx];
    x[3] = idx < N - 1 ? input[idx + 1] : 0.0f;
    x[4] = 0.0f;

    // Db4 DWT coefficients
    const float a = 0.4159877559829893f; // sqrt(2) / (1 + sqrt(2))
    const float b = -a;
    const float c = a;

    // Forward transform
    float y[4];
    y[0] = a * x[0] + b * x[1] + c * x[2] + a * x[3] + b * x[4];
    y[1] = a * x[0] - b * x[1] + c * x[2] - a * x[3] + b * x[4];
    y[2] = a * x[0] + b * x[1] - c * x[2] - a * x[3] - b * x[4];
    y[3] = a * x[0] - b * x[1] - c * x[2] + a * x[3] - b * x[4];

    // Store results
    input[idx] = y[0];  // WAW race here: multiple threads can write to the same address idx
    input[N + idx] = y[1];
    input[2 * N + idx] = y[2];
    input[3 * N + idx] = y[3];
}
