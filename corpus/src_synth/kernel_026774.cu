// task: Fused dHash: resize 1920x1080 to 9x8, grayscale, calculate diagonal (top-right vs bottom-left) differences, binarize, pack (uint8_t)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(char* src, int width, char* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 9 || idy >= 8) return;

    int x0 = idx * 213; // 1920 / 9
    int y0 = idy * 145; // 1080 / 8

    char gray0 = 0;
    for (int j = 0; j < 213; ++j) {
        for (int i = 0; i < 145; ++i) {
            gray0 += src[(y0 + i) * width + x0 + j];
        }
    }
    gray0 /= 31387; // 213 * 145

    int x1 = (idx + 1) * 213 - 1;
    int y1 = (idy + 1) * 145 - 1;

    char gray1 = 0;
    for (int j = 0; j < 213; ++j) {
        for (int i = 0; i < 145; ++i) {
            gray1 += src[(y1 + i) * width + x1 - j];
        }
    }
    gray1 /= 31387;

    // Swap the order of the write and read
    out[idx * 8 + idy] = (gray0 > gray1) ? 255 : 0;
}
