// task: Normal PDF calculation (float) using `__fdiv_rn` for divisions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input float, mean - mean of the distribution, std_dev - standard deviation of the distribution
// bounds: x, mean, std_dev are valid floats
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float *output, const float *x, const float *mean, const float *std_dev, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Remove the synchronization barrier to introduce a WAR race
        float diff = x[idx] - mean[0];
        __syncthreads();  // Commented out to remove the barrier
        float norm_const = __fdiv_rn(1.0f, std_dev[0] * sqrtf(2.0f * 3.141592653589793f));
        output[idx] = norm_const * expf(-__fdiv_rn(diff * diff, 2.0f * __powf(std_dev[0], 2.0f)));
    }
}
