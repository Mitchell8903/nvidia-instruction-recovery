// task: Sample from a truncated normal distribution for action exploration (float)
// injection_type: oob_read

// args:   mean: float, stddev: float, size: int, output: float*
// bounds: mean and stddev are valid floats; size is positive
// launch: grid-stride loop over output array

#include <cuda_runtime.h>

__device__ float box_muller(float u1, float u2) {
    float r = sqrt(-2.0f * log(u1));
    float theta = 2.0f * M_PI * u2;
    return r * cos(theta);
}

extern "C" __global__ void kernel_entry(float mean, float stddev, int size, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Generate two uniform random numbers
    float u1 = __sinf((float)(idx % 65535));
    float u2 = __sinf((float)((idx / 65535) % 65535));

    // Apply Box-Muller transform to generate a normal distribution
    float z = box_muller(u1, u2);

    // Truncate the normal distribution within [-3*stddev, 3*stddev]
    while (z < -3 * stddev || z > 3 * stddev) {
        u1 = __sinf((float)(idx % 65535));
        u2 = __sinf((float)((idx / 65535) % 65535));
        z = box_muller(u1, u2);
    }

    // Scale and shift to the desired mean and standard deviation
    float sampled_value = mean + stddev * z;

    output[idx] = sampled_value;
    output[idx + 1] = sampled_value; // Out-of-bounds write, accessible for some launch configurations
}
