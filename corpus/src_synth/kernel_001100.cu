// task: Adaptive Average pooling 1D, NCL, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input data in device memory; output: pointer to the output data in device memory; input_size: number of elements in the input; output_size: number of elements in the output
// bounds: input_size > 0, output_size > 0, input_size >= output_size * stride
// launch: gridDim.x = (output_size + blockDim.x - 1) / blockDim.x, blockDim.x must be a power of two

extern "C" __global__ void kernel_entry(float* input, float* output, int input_size, int output_size) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int o = tid; o < output_size; o += stride) {
        // Remove the atomicAdd and replace it with a plain non-atomic write
        float sum = 0.0f;
        int count = 0;
        const int start = o * input_size / output_size;
        const int end = (o + 1) * input_size / output_size;

        for (int i = start; i < end; ++i) {
            sum += input[i];
            ++count;
        }

        if (count > 0) {
            // WAW race introduced here
            output[o] = sum / count; // This is non-atomic and can lead to a data race
        }
    }
}
