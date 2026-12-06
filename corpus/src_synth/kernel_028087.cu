// task: Sinc interpolation resampling (float, for high quality sample rate conversion)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float* - pointer to input data array
//        output_data: float* - pointer to output data array
//        input_size: int - size of the input data array
//        output_size: int - size of the output data array
// bounds: input_size > 0, output_size > 0
// launch: gridDim.x * blockDim.x >= input_size / 2 && gridDim.y * blockDim.y >= output_size

__device__ float sinc(float x) {
    if (x == 0.0f) return 1.0f;
    return sin(x) / x;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int input_size, int output_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size / 2) return;

    const int out_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (out_idx >= output_size) return;

    float sum = 0.0f;
    for (int i = -input_size / 4; i <= input_size / 4; ++i) {
        const int in_idx = idx + i;
        if (in_idx < 0 || in_idx >= input_size) continue;

        float weight = sinc((out_idx * 1.0f / output_size - in_idx * 1.0f / input_size) * M_PI);
        sum += input_data[in_idx] * weight;
    }

    __syncthreads(); // Divergent barrier
    output_data[out_idx] = sum;
}
