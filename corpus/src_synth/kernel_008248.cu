// task: Apply 3x3 directional Sobel filter (e.g., 45-degree) for float image
// injection_type: waw_data_race

// args:   img_in: input image as a 2D array, width: image width, height: image height
// bounds: none, assumes square images with padding if necessary
// launch: grid stride loop, assuming square blocks
extern "C" __global__ void kernel_entry(float* img_in, int width, float* img_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= width) return; // Bounds check

    const float sobel_x[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    float gx = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i;
            int y = idy + j;

            if (x >= width || x < 0 || y >= width || y < 0) continue; // Bounds check

            gx += sobel_x[i + 1][j + 1] * img_in[y * width + x];
        }
    }

    // Inject WAW race
    img_out[idy * width + idx] = gx; // Non-atomic write instead of atomicAdd
}
