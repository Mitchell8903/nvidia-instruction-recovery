// task: Encode 8x8 block of quantized DCT coefficients using RLE (zero run-length coding, int)
// injection_type: waw_data_race

// args:   block_id: unique identifier for each block, data_ptr: pointer to the input DCT coefficients, output_ptr: pointer to the output RLE encoded data
// bounds: data_ptr is a 2D array of 8x8 blocks starting at (0,0), output_ptr has enough space to store the RLE encoded data
// launch: each block encodes its own 8x8 block

extern "C" __global__ void kernel_entry(int block_id, float* data_ptr, int* output_ptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 8 || idy >= 8) return; // Bounds check

    __shared__ int shared_data[64];
    long long linear_idx = idy * 8 + idx;
    shared_data[threadIdx.x] = __float2int_rn(data_ptr[linear_idx]);

    __syncthreads();

    if (threadIdx.x == 0) {
        int run_length = 1;
        int prev_value = shared_data[0];
        int output_index = block_id * 64; // Assuming max RLE encoding length of 64 for each block

        for (int i = 1; i < 64; ++i) {
            if (shared_data[i] == prev_value) {
                run_length++;
            } else {
                output_ptr[output_index++] = run_length;
                output_ptr[output_index++] = prev_value;
                prev_value = shared_data[i];
                run_length = 1;
            }
        }

        // Write the last run
        output_ptr[output_index++] = run_length;
        output_ptr[output_index++] = prev_value;

        // Remove the guard to cause a WAW race
        while (output_index < block_id * 64 + 128) {
            output_ptr[output_index++] = 0; // All threads will write here
        }
    }

    __syncthreads();
}
