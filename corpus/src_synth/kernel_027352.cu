// task: Extract RLE-encoded data for a single block from a grouped variable-length stream (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: Pointer to the input buffer containing the RLE-encoded data.
//         output_data: Pointer to the output buffer where the decoded data will be stored.
//         lengths: Array of lengths indicating the number of elements each block contributes to.
//         num_blocks: Number of blocks in the input and output buffers.
// bounds: Input and output buffers must be large enough to hold all encoded/decoded data.
// launch: Launch with grid stride loop over blocks, block size up to 256 threads.

extern "C" __global__ void kernel_entry(const int* input_data, int* output_data, const int* lengths, int num_blocks) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < num_blocks) {
        int block_length = lengths[global_id];
        int start_index = 0;
        for (int i = 0; i < global_id; ++i) {
            start_index += lengths[i];
        }
        int input_idx = start_index;
        int output_idx = start_index;

        while (input_idx < start_index + block_length) {
            int count, value;
            __ldg(&count);
            __ldg(&value);

            if (input_idx + count > start_index + block_length) {
                count = start_index + block_length - input_idx;
            }

            for (int j = 0; j < count; ++j) {
                output_data[output_idx++] = value;
            }
            input_idx += count;
        }
    }
}
