// task: 2D forward Haar DWT processing int16 data (row-wise)
// injection_type: oob_read

// args:   input_data: input 2D int16 data, output_data: output 2D int16 data, width: width of the input image, height: height of the input image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width / blockDim.x) * 2, gridDim.y = height, blockDim.x = width / 2, blockDim.y = 1

extern "C" __global__ void kernel_entry(int16_t* input_data, int16_t* output_data, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long row = blockIdx.y;

    if (idx >= width || row >= height) return;

    __shared__ int16_t shared_data[256];

    // Load data into shared memory
    long long global_idx = row * width + idx;
    shared_data[threadIdx.x] = input_data[global_idx];
    shared_data[threadIdx.x + blockDim.x] = input_data[global_idx + width / 2]; // oob_read here
    __syncthreads();

    // Perform Haar DWT
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int16_t a = shared_data[threadIdx.x];
            int16_t b = shared_data[threadIdx.x + s];
            shared_data[threadIdx.x] = (a + b) >> 1;
            shared_data[threadIdx.x + s] = a - b;
        }
        __syncthreads();
    }

    // Store results back to global memory
    output_data[global_idx] = shared_data[threadIdx.x];
    output_data[global_idx + width / 2] = shared_data[threadIdx.x + blockDim.x]; // oob_read here
}
