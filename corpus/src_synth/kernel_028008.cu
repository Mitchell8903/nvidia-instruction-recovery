// task: Hard clip `double` audio samples (in-place)
// injection_type: oob_read

#include <cuda_runtime.h>
#define MAX_VALUE 1.0
#define MIN_VALUE -1.0

__device__ void hardClip(double *sample, double maxValue, double minValue) {
    if (*sample > maxValue) {
        *sample = maxValue;
    } else if (*sample < minValue) {
        *sample = minValue;
    }
}

extern "C" __global__ void kernel_entry(double *audioSamples, int sampleCount) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= sampleCount) {  // Shift read index by +1
        hardClip(&audioSamples[idx], MAX_VALUE, MIN_VALUE);
    }
}
