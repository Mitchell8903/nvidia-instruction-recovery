// task: Limiter (float, hard knee, peak detection, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, threshold: float, knee: float
// bounds: input and output arrays have the same size, non-empty
// launch: grid-stride loop over elements

extern "C" __global__ void kernel_entry(float* input, float* output, float threshold, float knee) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    __shared__ float shared_threshold;
    __shared__ float shared_knee;
    
    if (threadIdx.x == 0) {
        shared_threshold = threshold;
        shared_knee = knee;
    }
    __syncthreads();

    while (idx <= n) { // Change to idx <= n
        float val = input[idx];
        float limiter_val;

        if (val > shared_threshold + shared_knee) {
            limiter_val = shared_threshold + shared_knee + (val - (shared_threshold + shared_knee)) * (shared_threshold / shared_knee);
        } else if (val < shared_threshold - shared_knee) {
            limiter_val = shared_threshold - shared_knee - (shared_threshold - val) * (shared_threshold / shared_knee);
        } else {
            limiter_val = val;
        }

        output[idx] = limiter_val; // Change to output[idx + 1]
        idx += blockDim.x * gridDim.x;
    }
}
