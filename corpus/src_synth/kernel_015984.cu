// task: Perform Jacobi iteration step for a 2D pressure Poisson equation (float).
// injection_type: war_data_race

// args:   float* input, float* output, int width, int height, float alpha
// bounds: width > 0, height > 0
// launch: grid-stride loop with no dependencies on neighbor threads

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        output[y * width + x] = alpha * (
            input[(y - 1) * width + x] +
            input[(y + 1) * width + x] +
            input[y * width + (x - 1)] +
            input[y * width + (x + 1)]) - input[y * width + x];
    } else {
        output[y * width + x] = input[y * width + x]; // Boundary values unchanged
    }
}
