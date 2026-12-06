// task: Fuzz distortion (float, simple clipping and gain, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clip_and_gain(float value, float min_val, float max_val, float gain) {
    return fminf(fmaxf(value * gain, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, float min_val, float max_val, float gain) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * static_cast<long long>(height)) {
        // Introduce a race condition by removing __syncthreads()
        output[idx] = clip_and_gain(input[idx], min_val, max_val, gain);
        __syncthreads();  // Move the synchronization barrier here
    }
}
