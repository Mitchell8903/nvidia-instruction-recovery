// task: Filter light samples based on path throughput (float, thresholding)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* samples, float threshold, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_samples) {  // Removed bounds guard
        if (samples[idx] < threshold) {
            samples[idx] = 0.0f;
        }
    }
}
