// task: Perform 2D Inverse 9/7 Wavelet Transform (float, one level, global memory)
// injection_type: oob_read

// args:   input_data: input 2D array of floats, output_data: output 2D array of floats, width: width of the 2D array, height: height of the 2D array
// bounds: width and height must be powers of 2
// launch: (width/16+1) x (height/16+1), block size (16,16)

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ float shared[16][17];

    // Load data into shared memory
    shared[threadIdx.y][threadIdx.x] = input_data[row * width + col];
    __syncthreads();

    // Wavelet Transform
    for (int s = 0; s < 4; ++s) {
        if ((col & 15) != s) continue;

        float a = shared[threadIdx.y][threadIdx.x - s];  // OOB read here
        float d = shared[threadIdx.y][threadIdx.x + s];

        shared[threadIdx.y][threadIdx.x] = (a + d) * 0.7071f;
        shared[threadIdx.y][threadIdx.x + 16] = (d - a) * 0.7071f;

        __syncthreads();

        if ((row & 15) != s) continue;

        float h = shared[threadIdx.y][threadIdx.x];
        float v = shared[threadIdx.y + 16][threadIdx.x];

        output_data[row * width + col] = (h + v) * 0.7071f;
        output_data[(row + height/2) * width + col] = (v - h) * 0.7071f;
    }

    __syncthreads();
}
