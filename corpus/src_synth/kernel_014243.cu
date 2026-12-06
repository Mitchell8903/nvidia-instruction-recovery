// task: 2D inverse Sym2 DWT column-wise on float data (out-of-place)
// injection_type: divergent_thread

// args:   in - input data, out - output data, strideX - width of the input matrix
// bounds: in and out are not overlapping, 0 <= x < strideX * height, 0 <= y < height
// launch: gridDim.x == (height + blockDim.y - 1) / blockDim.y, blockDim.y == min(height, warpSize)

extern "C" __global__ void kernel_entry(float* in, float* out, int height, int width) {
    const int x = blockIdx.x * blockDim.y + threadIdx.y;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform inverse Sym2 DWT column-wise
    int idx = x * height + y;
    float a = in[idx];
    float b = in[idx + height];

    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence

    out[idx] = 0.5f * (a - b);
    out[idx + height] = 0.5f * (b + a);
}
