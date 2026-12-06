// task: Perform 2D cubic interpolation of terrain elevation (float).
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* output, const float* input_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        // Remove the guard to introduce a WAW race
        output[idx] = 0.0f;  // Non-atomic write instead of atomic operation
    }
}
