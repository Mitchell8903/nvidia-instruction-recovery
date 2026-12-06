// task: Spectral gating for noise reduction (float, frequency domain, applies threshold)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float* - input signal in frequency domain
// bounds: N > 0, stride > 0
// launch: grid-stride loop over N elements, block size <= N, stride multiple of blockDim.x
extern "C" __global__ void kernel_entry(float* input, int N, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop
    while (idx < N) {
        if (input[idx] > threshold) {
            input[idx] -= threshold;
        } else if (input[idx] < -threshold) {
            input[idx] += threshold;
        }
        idx += gridDim.x * blockDim.x;
    }
}
