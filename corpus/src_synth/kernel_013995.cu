// task: Float 1D Pulse-Code Modulation (PCM) encoding (quantization)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float array, size: int
// bounds: size > 0
// launch: grid-stride loop with shared memory for cache

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    extern __shared__ float s_input[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    s_input[threadIdx.x] = input[index];
    // Removed the syncthreads here

    // PCM encoding: quantize to nearest integer
    int quantized = static_cast<int>(s_input[threadIdx.x]);

    // Clamp to valid range for float16
    quantized = max(-32768, min(32767, quantized));

    output[index] = static_cast<float>(quantized);
}
