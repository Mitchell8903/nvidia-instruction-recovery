// task: Generate rate-distortion curve points for a single image block (float, varying quantization)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float* - input image data
// bounds: block_size = blockDim.x * blockDim.y; output must fit in shared memory
// launch: grid-stride loop with varying quantization levels

extern "C" __global__ void kernel_entry(float* input, float* output, int block_size, int num_quant_levels) {
    extern __shared__ float s_output[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long s_idx = threadIdx.x;

    if (idx < block_size) {
        s_output[s_idx] = input[idx];
    }

    __syncthreads();

    for (int q = 0; q < num_quant_levels; ++q) {
        float quant_level = (q + 1.0f) / num_quant_levels;
        float quantized_value = round(s_output[s_idx] / quant_level) * quant_level;

        if (idx < block_size) {
            output[idx * num_quant_levels + q] = quantized_value; // OOB WRITE: idx * num_quant_levels + q
        }
    }

    __syncthreads();
}
