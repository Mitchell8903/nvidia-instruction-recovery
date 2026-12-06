// task: Estimate local image orientation (float32, 5x5 window, gradient-based)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* inputImage, float* outputOrientations) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 5 && x < gridDim.x * blockDim.x - 5 && y >= 5 && y < gridDim.y * blockDim.y - 5) {
        float gx = 0.0f, gy = 0.0f;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                const int idx = y * gridDim.x * blockDim.x + x;
                const float pixelValue = inputImage[idx + dx * blockDim.x + dy];
                gx += pixelValue * (dx == 0 ? 0 : dx);
                gy += pixelValue * (dy == 0 ? 0 : dy);
            }
        }

        const float orientation = atan2(gy, gx);
        outputOrientations[x] = orientation; // WAW data race here
    }
}
