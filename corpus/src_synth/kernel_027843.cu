// task: Swap stereo channels (in-place `float` interleaved samples)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *samples - pointer to interleaved stereo samples
// bounds: samples is valid for at least 2 elements
// launch: threads per block >= 1, blocks per grid = (num_samples + 255) / 256

__device__ void swapChannels(float &a, float &b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float *samples) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= 2 && index % 4 < 3) {
        long long pairIndex = index - 1;
        swapChannels(samples[index], samples[pairIndex]); // OOB write: samples[index] is one past the allocated range
    }
}
