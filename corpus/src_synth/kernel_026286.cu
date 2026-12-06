// task: Generate random samples from a truncated Exponential distribution (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   base: base of the exponent (lambda), dist_min: minimum value, dist_max: maximum value
// bounds: 0 <= base < infinity, dist_min < dist_max
// launch: grid-stride loop; block size must be 1
extern "C" __global__ void kernel_entry(float* output, float base, float dist_min, float dist_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    while (true) {
        float u = __sinf(2.0f * 3.14159265358979323846f * idx) / (float)RAND_MAX; // Generate a uniform random number in [0, 1)
        if (u > 0 && u < dist_max) {
            float x = -log(1.0f - u) / base;
            if (x >= dist_min && x <= dist_max) {
                output[idx] = x;
                break;
            }
        }
    }
}
