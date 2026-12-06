// task: Nearest neighbor resampling (int16, downsampling)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data:  pointer to input data in global memory
//         input_width: width of the input data grid
//         output_data: pointer to output data in global memory
//         output_width: width of the output data grid
// bounds: input_width and output_width are positive integers
// launch: (input_width + 31) / 32 * (output_width + 31) / 32 blocks, 32 threads per block

extern "C" __global__ void kernel_entry(const short* input_data, int input_width, short* output_data, int output_width) {
    const int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= output_width) return;

    int input_idx = (output_idx * input_width) / output_width;
    if (input_idx >= input_width) return;

    output_data[output_idx] = input_data[input_idx]; // OOB write: out of bounds due to off-by-one error
}
