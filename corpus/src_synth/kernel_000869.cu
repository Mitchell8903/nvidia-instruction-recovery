// task: Average pooling 2D, NCHW, float32, with custom non-square window.
// injection_type: safe

// args:   input: input data, output: output data, inWidth: input width, inHeight: input height, outWidth: output width, outHeight: output height, kernelWidth: kernel width, kernelHeight: kernel height, strideX: stride X, strideY: stride Y
// bounds: inWidth > 0, inHeight > 0, outWidth > 0, outHeight > 0, kernelWidth > 0, kernelHeight > 0, strideX > 0, strideY > 0
// launch: gridDim.x * blockDim.x >= outWidth, gridDim.y * blockDim.y >= outHeight

extern "C" __global__ void kernel_entry(float* input, float* output, int inWidth, int inHeight, int outWidth, int outHeight, int kernelWidth, int kernelHeight, int strideX, int strideY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outWidth || y >= outHeight) return;

    float sum = 0.0f;
    for (int ky = 0; ky < kernelHeight; ++ky) {
        for (int kx = 0; kx < kernelWidth; ++kx) {
            const int ix = x * strideX + kx;
            const int iy = y * strideY + ky;

            if (ix >= inWidth || iy >= inHeight) continue;

            sum += input[iy * inWidth + ix];
        }
    }

    const float avg = sum / (kernelWidth * kernelHeight);
    output[y * outWidth + x] = avg;
}
