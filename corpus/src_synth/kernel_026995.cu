// task: Simulate scalar quantization on `float` audio samples.
// injection_type: safe

// args:   in_samples: Input float audio samples to quantize.
// bounds: in_samples is not null and has a size of at least gridDim.x * blockDim.x
// launch: Each thread processes one sample

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in_samples, int num_levels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_levels) return;

    float sample = in_samples[idx];
    float min_val = -1.0f;
    float max_val = 1.0f;

    // Scale the sample to [0, 1] range
    float scaled_sample = (sample - min_val) / (max_val - min_val);

    // Quantize the scaled sample
    int quantized_index = static_cast<int>(scaled_sample * num_levels);

    // Clamp the quantized index within valid bounds
    quantized_index = max(0, min(num_levels - 1, quantized_index));

    // Store the quantized result back in shared memory
    __shared__ float shared_quantized_samples[256];
    shared_quantized_samples[threadIdx.x] = quantized_index;

    // Synchronize threads to ensure all writes are complete before reading
    __syncthreads();

    // Write the quantized sample back to global memory
    in_samples[idx] = shared_quantized_samples[threadIdx.x];
}
