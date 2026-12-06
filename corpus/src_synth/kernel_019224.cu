// task: Box filter aggregation (half cost volume, 5x5 window, shared memory)
// injection_type: oob_read

// args:   input: Input image data, output: Output filtered image, width: Image width, height: Image height
// bounds: width >= 5, height >= 5
// launch: gridDim.x = (width + 4) / 5, gridDim.y = (height + 4) / 5, blockDim.x = 5, blockDim.y = 5

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height)
        return;

    extern __shared__ float shared[];
    float sum = 0.0f;

    for (int ky = -2; ky <= 2; ++ky)
    {
        for (int kx = -2; kx <= 2; ++kx)
        {
            const int x = idx + kx;
            const int y = idy + ky;

            if (x >= 0 && x < width && y >= 0 && y < height)
                shared[threadIdx.y * blockDim.x + threadIdx.x] = input[y * width + x];
            else
                shared[threadIdx.y * blockDim.x + threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

    for (int ky = -2; ky <= 2; ++ky)
    {
        for (int kx = -2; kx <= 2; ++kx)
        {
            sum += shared[(threadIdx.y + ky) * blockDim.x + threadIdx.x + kx + 1]; // Out-of-bounds read here
        }
    }

    output[idy * width + idx] = sum / 25.0f;
}
