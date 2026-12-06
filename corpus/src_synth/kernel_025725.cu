// task: Generate standard normal doubles using Box-Muller transform per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>
#define M_PI 3.14159265358979323846

__device__ double uniform_double(long long seed) {
    return static_cast<double>(seed) / (RAND_MAX + 1);
}

__device__ double box_muller(double u1, double u2) {
    double r = sqrt(-2.0 * log(u1));
    double theta = 2.0 * M_PI * u2;
    return r * cos(theta);
}

extern "C" __global__ void kernel_entry(double* output, long long seed_offset) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double u1 = uniform_double(seed_offset + idx);
    double u2 = uniform_double(seed_offset + idx + 1); // Removed syncthreads here
    double result = box_muller(u1, u2);
    output[idx] = result; // Moved write before read
}
