// task: Transposed convolution 2D, NHWC, float32, fused bias.
// injection_type: waw_data_race

// args:   out_ptr (output tensor), in_ptr (input tensor), weights_ptr (convolutional filter), bias_ptr (bias), stride (stride of convolution), padding (padding of convolution), input_shape (shape of input tensor)
// bounds: input_shape[0] > 0, input_shape[1] > 0, input_shape[2] > 0, input_shape[3] > 0, weights_ptr must be accessible at least (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3]), bias_ptr must be accessible at least output_shape[3]
// launch: gridDim.x = (output_shape[0] + blockDim.x - 1) / blockDim.x, gridDim.y = (output_shape[1] + blockDim.y - 1) / blockDim.y, blockDim.x and blockDim.y are powers of two, stride and padding must be non-negative

extern "C" __global__ void kernel_entry(float* out_ptr, const float* in_ptr, const float* weights_ptr, const float* bias_ptr, int stride, int padding, const int input_shape[4], const int output_shape[4]) {
    int batch = blockIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.z * blockDim.z + threadIdx.z;

    if (batch >= output_shape[0] || row >= output_shape[1] || col >= output_shape[2]) return;

    int in_row_start = max(0, row - padding);
    int in_col_start = max(0, col - padding);

    float out_value = bias_ptr[col];

    for (int i = 0; i < input_shape[3]; ++i) {
        int in_row_end = min(in_row_start + stride, input_shape[1]);
        int in_col_end = min(in_col_start + stride, input_shape[2]);

        for (int r = in_row_start; r < in_row_end; ++r) {
            for (int c = in_col_start; c < in_col_end; ++c) {
                int in_idx = (batch * input_shape[1] + r) * input_shape[2] + c;
                int weight_idx = (col * stride + c - in_col_start) * input_shape[3] + i;

                out_value += weights_ptr[weight_idx] * in_ptr[in_idx];
            }
        }
    }

    int out_idx = (batch * output_shape[1] + row) * output_shape[2] + col;
    out_ptr[out_idx] = out_value;  // Vulnerable line: non-atomic write instead of atomicAdd
}
