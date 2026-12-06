// task: Voice activity detection (VAD) using energy and zero-crossing (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float array of audio samples, length: int number of samples
// bounds: input must be non-empty, length > 0
// launch: grid-stride loop over samples

__device__ bool is_zero_crossing(float prev, float curr) {
    return (prev * curr < 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(length)) return;

    float energy = 0.0f;
    bool prev_crossing = false;
    bool current_crossing = false;

    for (long long i = idx; i < length; i += gridDim.x * blockDim.x) {
        energy += input[i] * input[i];
        prev_crossing = current_crossing;
        current_crossing = is_zero_crossing(i > 0 ? input[i - 1] : 0.0f, input[i]);
    }

    __shared__ float shared_energy[256];
    shared_energy[threadIdx.x] = energy / length;
    __syncthreads();

    if (threadIdx.x == 0) {
        output[idx] = shared_energy[0];
    }
}
