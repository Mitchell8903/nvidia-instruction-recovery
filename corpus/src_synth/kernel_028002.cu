// task: Vowel filter (float, cascaded biquads mimicking vocal tract formants)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input audio data
// bounds: input is a valid pointer to at least gridDim.x * blockDim.x floats
// launch: 1D block and grid, where threads correspond to samples
extern "C" __global__ void kernel_entry(float* input) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x * blockDim.x)) return;

    float sample = input[idx];

    // Simulate vocal tract formants using cascaded biquads
    // Coefficients for three biquads (simplified model)
    const float a0 = 1.0f, a1 = -1.732f, a2 = 0.866f;
    const float b0 = 0.5f, b1 = 0.0f, b2 = -0.5f;

    static __shared__ float x[3];
    static __shared__ float y[3];

    if (threadIdx.x < 3) {
        x[threadIdx.x] = idx > 2 ? input[idx - 3] : 0.0f;
        y[threadIdx.x] = idx > 2 ? input[idx - 3] * b2 : 0.0f;
    }
    // Removed __syncthreads() here

    // Cascaded biquads
    sample = a0 * sample + a1 * x[0] + a2 * x[1];
    sample += b0 * y[2] + b1 * y[1] + b2 * y[0];

    // Update shared memory for next iteration
    x[2] = x[1];
    x[1] = sample;
    y[2] = y[1];
    y[1] = y[0];
    y[0] = sample;

    __syncthreads();

    input[idx] = sample;
}
