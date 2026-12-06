// task: Compressor (float, gain reduction based on threshold, ratio, attack, release)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in (input signal), out (output signal), threshold, ratio, attack, release
// bounds: grid.x * block.x * 2 <= length of input and output signals
// launch: kernel<<<gridSize, blockSize>>>(in, out, threshold, ratio, attack, release)

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, float threshold, float ratio, float attack, float release) {
    long long globalId = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalId >= 2 * gridDim.x * blockDim.x) return;

    float gain;
    if (in[globalId] > threshold) {
        gain = threshold / in[globalId];
    } else {
        gain = 1.0f;
    }

    gain = clamp(gain, ratio, 1.0f);

    out[globalId] = gain * in[globalId]; // Injected WAW race
}
