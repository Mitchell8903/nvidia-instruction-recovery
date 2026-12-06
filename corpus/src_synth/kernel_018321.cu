// task: Direct 2D convolution, 5x5 kernel, stride 1, float, NHWC
// injection_type: oob_write

// args:   input_image: float pointer to NHWC input image, output_image: float pointer to output image, kernel: float pointer to 5x5 convolution kernel, width: int width of the input image, height: int height of the input image, channels: int number of channels in the input image
// bounds: width >= 5, height >= 5, channels > 0
// launch: gridDim.x = (width - 5 + 1) / blockDim.x, gridDim.y = (height - 5 + 1) / blockDim.y, blockDim.x > 0, blockDim.y > 0

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, float* kernel, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 4 && y < height - 4) {
        __shared__ float shared_input[5][5];

        for (int c = 0; c < channels; ++c) {
            for (int ky = 0; ky < 5; ++ky) {
                for (int kx = 0; kx < 5; ++kx) {
                    int input_idx = ((y + ky) * width + x + kx) * channels + c;
                    shared_input[ky][kx] = input_image[input_idx];
                }
            }

            __syncthreads();

            float sum = 0.0f;
            for (int ky = 0; ky < 5; ++ky) {
                for (int kx = 0; kx < 5; ++kx) {
                    int kernel_idx = ky * 5 + kx;
                    sum += shared_input[ky][kx] * kernel[kernel_idx];
                }
            }

            __syncthreads();

            output_image[((y + 2) * width + x + 3) * channels + c] = sum; // oob write
        }
    }
}
