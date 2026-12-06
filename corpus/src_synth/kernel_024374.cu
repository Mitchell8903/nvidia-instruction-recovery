// task: Bilinear 2D image interpolation for a batch of images (float, one image per block)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float scale_factor) {
    const int numImages = gridDim.x * blockDim.x / (width * height);
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height * numImages) return;

    const int x = index % width;
    const int y = index / width;
    const float scaled_x = x * scale_factor;
    const float scaled_y = y * scale_factor;
    const int x1 = static_cast<int>(scaled_x);
    const int y1 = static_cast<int>(scaled_y);
    const float dx = scaled_x - x1;
    const float dy = scaled_y - y1;

    __shared__ float shared[4];
    if (x1 >= 0 && x1 < width && y1 >= 0 && y1 < height) {
        shared[0] = input[(y1 * width + x1)];
        shared[1] = input[(y1 * width + min(x1 + 1, width - 1))];
    }
    if (x1 >= 0 && x1 < width && y1 + 1 >= 0 && y1 + 1 < height) {
        shared[2] = input[((y1 + 1) * width + x1)];
        shared[3] = input[((y1 + 1) * width + min(x1 + 1, width - 1))];
    }
    __syncthreads();

    const float interpolated_value = (1.0f - dx) * ((1.0f - dy) * shared[0] + dy * shared[2]) + dx * ((1.0f - dy) * shared[1] + dy * shared[3]);
    output[index] = interpolated_value;
}
