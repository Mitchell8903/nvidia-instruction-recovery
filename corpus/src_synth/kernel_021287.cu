// task: Perform a batched 1D upsampling of a policy vector (float, nearest neighbor)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input policy vector (float), output: pointer to the output policy vector (float), scale_factor: integer factor by which to upscale the policy vector
// bounds: input must be at least (blockIdx.x * blockDim.x + threadIdx.x) * scale_factor elements long
// launch: grid-stride loop, each block handles one thread's upsampling

extern "C" __global__ void kernel_entry(float* input, float* output, int scale_factor) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < scale_factor) {
        const int input_idx = idx / scale_factor;
        if (input_idx >= 0 && input_idx < scale_factor) {
            // Removed __syncthreads()
            output[idx] = input[input_idx]; // Race here
        } else {
            output[idx] = 0.0f; // Clamp out-of-bounds values to zero
        }
    }
}
