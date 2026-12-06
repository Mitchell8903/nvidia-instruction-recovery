// task: Remove small isolated regions from a binary mask (area filtering, after CCL)
// injection_type: war_data_race

// args:   input_mask: input binary mask, output_mask: output binary mask, min_area: minimum area to keep
// bounds: input_mask and output_mask have the same dimensions
// launch: 1D grid with each thread processing one pixel

extern "C" __global__ void kernel_entry(char* input_mask, char* output_mask, int width, int height, int min_area) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long x = idx % width;
    long long y = idx / width;

    if (input_mask[idx] == 1) {
        char* row = input_mask + y * width;
        int count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                long long nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    count += row[nx];
                }
            }
        }
        // Removed __syncthreads()
        output_mask[idx] = count >= min_area ? 1 : 0;
    } else {
        output_mask[idx] = 0;
    }
}
