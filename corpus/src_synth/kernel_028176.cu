// task: Batched Hanning window on int16 frames, converting to float for computation
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float hanning(int16_t value) {
    const float scale = 0.5f;
    return scale * (1.0f - __cosf(2.0f * M_PI * (value + 0.5f) / 32768.0f));
}

extern "C" __global__ void kernel_entry(int16_t* input, float* output, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = hanning(input[idx]); // Removed __syncthreads()
    }
}
