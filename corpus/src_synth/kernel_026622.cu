// task: Apply 2D Haar wavelet transform to 32x32 float image (single decomposition level)
// injection_type: divergent_thread

// args:   input: input 32x32 float image, output: transformed 32x32 float image
// bounds: input must be 32x32
// launch: grid stride loop over blocks

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int w = 32;
    const int h = 32;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < w * h) {
        int x = idx % w;
        int y = idx / w;

        // Downscaling
        float downscale = 0.5f;
        float sum1 = input[y * w + x] + input[y * w + (x + 1)] + input[(y + 1) * w + x] + input[(y + 1) * w + (x + 1)];
        output[y * w + x] = sum1 * downscale;

        // Upscaling
        float upscale = 2.0f;
        if (x % 2 == 0 && y % 2 == 0) {
            output[y * w + x] = upscale * output[y * w + x];
        } else if (x % 2 != 0 && y % 2 == 0) {
            output[y * w + x] = upscale * (output[y * w + x - 1] + output[y * w + x]);
        } else if (x % 2 == 0 && y % 2 != 0) {
            output[y * w + x] = upscale * (output[(y * w + x) - w] + output[y * w + x]);
        } else if (x % 2 != 0 && y % 2 != 0) {
            output[y * w + x] = upscale * (output[(y * w + x) - w] + output[(y * w + x) - w + 1] + output[y * w + x - 1] + output[y * w + x]);
        }

        // Introduce barrier divergence
        if (x < 16) {
            __syncthreads();
        }
    }
}
