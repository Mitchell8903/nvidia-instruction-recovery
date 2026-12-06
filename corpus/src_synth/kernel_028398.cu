// task: Global variance normalization for half MFCC features (pre-computed std dev)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* mean, const float* stddev, int numFeatures) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numFeatures) return;

    // Out-of-bounds read vulnerability
    output[idx] = (input[idx] - mean[idx]) / stddev[idx];
}
