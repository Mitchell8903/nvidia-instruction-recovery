// task: Convolutional Layer backward pass for inputs (gradient wrt input feature map)
// injection_type: oob_write

// args:   filter_data: float pointer to the filter data, grad_output: float pointer to the gradient output, grad_input: float pointer to the gradient input, input_shape: 4-element int array representing the shape of the input tensor (N, C, H, W), kernel_size: 2-element int array representing the size of the kernel (h, w)
// bounds: N > 0, C > 0, H > 0, W > 0, h > 0, w > 0
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= C, gridDim.z * blockDim.z >= (H - h + 1) * (W - w + 1)

extern "C" __global__ void kernel_entry(
    const float* filter_data,
    const float* grad_output,
    float* grad_input,
    const int* input_shape,
    const int* kernel_size
) {
    const int N = input_shape[0];
    const int C = input_shape[1];
    const int H = input_shape[2];
    const int W = input_shape[3];
    const int h = kernel_size[0];
    const int w = kernel_size[1];

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int c_start = blockIdx.y * blockDim.y + threadIdx.y;
    for (int c = c_start; c < C; c += blockDim.y * gridDim.y) {
        const int h_out = blockIdx.z / (W - w + 1);
        const int w_out = blockIdx.z % (W - w + 1);

        float sum = 0.0f;
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                const int input_idx = n * C * H * W + c * H * W + (h_out + i) * W + (w_out + j);
                const int filter_idx = c * h * w + i * w + j;
                if (input_idx >= N * C * H * W || filter_idx >= C * h * w) continue;

                sum += grad_output[input_idx] * filter_data[filter_idx];
            }
        }

        const int input_idx = n * C * H * W + c * H * W + h_out * W + w_out;
        if (input_idx < N * C * H * W) {
            grad_input[input_idx + 1] += sum; // Out-of-bounds write
        }
    }
}
