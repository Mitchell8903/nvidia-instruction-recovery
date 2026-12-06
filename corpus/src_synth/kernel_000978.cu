// task: Pad 2D tensor with constant value, float32.
// injection_type: divergent_thread

// args:   input: Input 2D tensor of floats, output: Output 2D tensor of floats, pad_value: float value to use for padding, pad_width: number of elements to pad on each side (total padding is pad_width * 2), in_rows: number of rows in the input tensor, in_cols: number of columns in the input tensor
// bounds: input and output tensors are allocated with enough space for padding, pad_width is non-negative
// launch: grid-stride loop over the output tensor elements

extern "C" __global__ void kernel_entry(float* input, float* output, float pad_value, int pad_width, int in_rows, int in_cols) {
    const int out_row = blockIdx.y * blockDim.y + threadIdx.y;
    const int out_col = blockIdx.x * blockDim.x + threadIdx.x;

    const int in_row = out_row - pad_width;
    const int in_col = out_col - pad_width;

    if (out_row >= pad_width && out_row < in_rows + pad_width && out_col >= pad_width && out_col < in_cols + pad_width) {
        output[out_row * (in_cols + 2 * pad_width) + out_col] = input[in_row * in_cols + in_col];
    } else {
        __syncthreads();
        output[out_row * (in_cols + 2 * pad_width) + out_col] = pad_value;
    }
}
