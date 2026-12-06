// task: Generate `double` log-normal random numbers for financial stock price changes.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mean (mean of the normal distribution), sigma (stddev of the normal distribution), output (output array)
// bounds: mean and sigma are non-negative, output is a pointer to double array of sufficient size
// launch: grid-stride loop, bounds-checked

__device__ double random_double() {
    unsigned int seed = clock64();
    return __sinf(seed) * 0.5 + 0.5;
}

extern "C" __global__ void kernel_entry(double mean, double sigma, double* output) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        // Generate normal random number
        double u1 = random_double();
        double u2 = random_double();
        double z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
        double z1 = sqrt(-2.0 * log(u1)) * sin(2.0 * M_PI * u2);

        // Transform to log-normal distribution
        double x = mean + sigma * z0;

        output[index] = exp(x);  // WAW race introduced here: multiple threads write to the same memory address
    }
}
