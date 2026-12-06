// task: Fused log-Mel, 20 MFCC, and liftering for half frames
// injection_type: oob_write

#include <cuda_runtime.h>

#define NUM_MFCC 20

__device__ float safe_log(float x) {
    return (x > 1e-10f) ? logf(x) : -1e10f;
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int num_frames
) {
    int frame = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame >= num_frames / 2) return;

    for (int i = 0; i <= NUM_MFCC; ++i) { // Change from < to <=
        long long idx = frame * NUM_MFCC + i;
        float log_mel = safe_log(input[idx]);
        output[idx] = log_mel * (1.0f + 20.0f); // Liftering
    }
}
