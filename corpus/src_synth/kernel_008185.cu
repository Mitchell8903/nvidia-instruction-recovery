// task: Apply 3x3 Gaussian blur to float image with per-channel coefficients
// injection_type: waw_data_race

// args:   in_image: input 3x3 float image, out_image: output 3x3 float image, weights: 9-element array of per-channel Gaussian blur coefficients
// bounds: input and output images are 3x3 floats, weights is an array of 9 floats
// launch: grid[1][1], block[3][3]

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, const float* weights) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 3 || y >= 3) return;

    float sum[4] = {0.0f};
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 3 || ny >= 3) continue;

            float weight = weights[(dy + 1) * 3 + (dx + 1)];
            sum[0] += in_image[ny * 4 + nx] * weight;
            sum[1] += in_image[ny * 4 + nx + 1] * weight;
            sum[2] += in_image[ny * 4 + nx + 2] * weight;
            sum[3] += in_image[ny * 4 + nx + 3] * weight;
        }
    }

    out_image[y * 4 + x] = sum[0];
    out_image[y * 4 + x + 1] = sum[1];
    out_image[y * 4 + x + 2] = sum[2];
    out_image[y * 4 + x + 3] = sum[3];
}
