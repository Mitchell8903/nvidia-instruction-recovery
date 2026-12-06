// task: Apply Gaussian blur (sigma=1.0, 5x5 kernel) to float image.
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* img, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float weight = expf(-(kx * kx + ky * ky) / 2.0f);
            sum += img[ny * width + nx] * weight;
        }
    }

    img[y * width + x] = sum / (2 * M_PI * 1.0f); // Normalize by the total weight
}
