// task: Bi-directional prediction for 16x16 block (L0/L1 weighted average, uint8)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, const float* weights_l0, const float* weights_l1) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 256 || y >= 256) return;

    const int idx_center = y * 256 + x;
    float sum_l0 = 0.0f, sum_l1 = 0.0f;
    unsigned char sum_output = 0;

    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx >= 0 && nx < 256 && ny >= 0 && ny < 256) {
                const int idx = ny * 256 + nx;
                const unsigned char val = input[idx];

                if (dx == 0 && dy == 0) continue;

                sum_l1 += weights_l1[(dx + 1) / 2 * 2 + (dy + 1) / 2] * val; // Swap order of read and write
                sum_l0 += weights_l0[(dx + 1) / 2 * 2 + (dy + 1) / 2] * val;

                sum_output += val;
            }
        }
    }

    const float avg_l0 = sum_l0 / sum_output;
    const float avg_l1 = sum_l1 / sum_output;

    output[idx_center] = static_cast<unsigned char>((avg_l0 + avg_l1) * 0.5f);
}
