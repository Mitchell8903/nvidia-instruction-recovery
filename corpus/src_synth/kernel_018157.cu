// task: Compute Laplacian of Gaussian (LoG) 5x5 (float32, fused Gaussian + Laplacian)
// injection_type: safe

// args:   in: input image, out: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: (width / blockDim.x + 1) x (height / blockDim.y + 1)

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float Gaussian[25] = {0.003671, 0.014234, 0.028386, 0.033191, 0.028386, 
                              0.014234, 0.058507, 0.117766, 0.117766, 0.058507, 
                              0.028386, 0.117766, 0.241935, 0.117766, 0.028386, 
                              0.014234, 0.058507, 0.117766, 0.058507, 0.014234, 
                              0.003671, 0.014234, 0.028386, 0.033191, 0.028386};
    const float Laplacian[25] = {0.0, -1.0, 0.0, -1.0, 4.0, 
                               -1.0, -4.0, -7.0, -4.0, -1.0, 
                                0.0, -7.0, 18.0, -7.0, 0.0, 
                               -1.0, -4.0, -7.0, -4.0, -1.0, 
                                0.0, -1.0, 0.0, -1.0, 0.0};

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int idx = y + i * width + x + j;
            if (idx >= 0 && idx < width * height) {
                sum += in[idx] * Gaussian[(i + 2) * 5 + (j + 2)] * Laplacian[(i + 2) * 5 + (j + 2)];
            }
        }
    }

    out[y * width + x] = sum;
}
