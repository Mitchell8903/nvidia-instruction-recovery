// task: Update 2D Lenia next state for `float` cells, using a `cuda::memcpy_async` for state swap after computation.
// injection_type: waw_data_race

// args:   float *state, int width, int height
// bounds: width > 0, height > 0
// launch: width and height must be multiples of the block size

extern "C" __global__ void kernel_entry(float *state, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_state[256]; // Adjust size as needed

    // Load into shared memory
    int idx = y * width + x;
    shared_state[threadIdx.x] = state[idx];
    __syncthreads();

    // Perform the computation (example: sum of neighboring cells)
    float new_value = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                new_value += shared_state[ny * width + nx];
            }
        }
    }

    // Store the result back to global memory
    state[idx] = __float2int_rn(new_value); // Introduce WAW race by using non-atomic write
}
