// task: 2D 9-point stencil for diffusion (double)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(double* input, double* out, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx < 1 || idx >= width + 1 || idy < 1 || idy >= width + 1) return;

    double sum = 0.0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += input[(idy + j) * (width + 2) + idx + i];
        }
    }

    __syncthreads(); // Remove this barrier to introduce the WAR race

    out[idy * width + idx] = sum / 9.0;
}
