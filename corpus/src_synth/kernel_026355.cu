// task: Calculate 1D integral of a discontinuos function using LCG RNG, per-thread state, and Kahan summation (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_min - start of integration interval
//         x_max - end of integration interval
//         num_samples - number of samples to use for integration
// bounds: x_min, x_max > 0; num_samples > 0
// launch: any grid/block config
extern "C" __global__ void kernel_entry(float* output, const float x_min, const float x_max, const int num_samples) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_samples) return;

    // LCG RNG parameters
    const unsigned long long a = 1664525;
    const unsigned long long c = 1013904223;
    const unsigned long long m = 1ULL << 32;
    unsigned int seed = tid + blockIdx.x * blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (int i = 0; i < num_samples / blockDim.x / gridDim.x; ++i) {
        // Generate random number
        seed = (a * seed + c) % m;
        float x = x_min + (x_max - x_min) * (float(seed) / float(m));

        // Kahan summation
        float y = fmaf(0.5f, 1.0f / (i + 1), -0.5f / (i + 2));
        float t = sum + y;
        if (fabs(y) > fabs(sum)) {
            t = y + sum;
            sum = t - y;
        } else {
            sum = t;
        }
    }

    // Store result
    output[0] = sum * (x_max - x_min);
}
