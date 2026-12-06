// task: Dilation of a 2D binary image using cross-shaped kernel (plus-sign)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(char* d_output, const char* d_input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    bool dilated = false;
    for (int dx = -1; dx <= 1 && !dilated; ++dx) {
        for (int dy = -1; dy <= 1 && !dilated; ++dy) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                dilated = d_input[ny * width + nx] == 1;
            }
        }
    }

    // Injected vulnerability
    d_output[y * width + x] = dilated ? 1 : 0; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
