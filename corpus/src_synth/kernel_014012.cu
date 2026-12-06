// task: Float 1D Pitch Detection (Autocorrelation Function based)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input signal as a pointer to float array, length: number of elements in input array, pitch_length: half-length for autocorrelation
// bounds: length > 0, pitch_length <= length / 2
// launch: grid stride loop; assume linear launch with blockDim.x >= 1
extern "C" __global__ void kernel_entry(float* input, float* output, int length, int pitch_length) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (tid < 32 && idx < length - pitch_length) { // Introduce divergence
        float sum = 0.0f;
        for (int i = 0; i <= pitch_length; ++i) {
            sum += input[idx + i] * input[idx + pitch_length - i];
        }
        output[idx] = sum / (pitch_length + 1);
    } else {
        output[idx] = 0.0f;
    }

    __syncthreads(); // Introduce barrier divergence
}
