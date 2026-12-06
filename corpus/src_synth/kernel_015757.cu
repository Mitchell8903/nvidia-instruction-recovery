// task: Perform `short` integer conversion of `float` surface albedo values.
// injection_type: raw_data_race

// args:   float* input, short* output, int width, int height
// bounds: input is a 2D array of floats with dimensions width x height; output is a 2D array of shorts with the same dimensions
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* input, short* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float albedo = input[y * width + x];
        __syncthreads();  // Remove this barrier
        short converted_albedo = static_cast<short>(albedo);
        output[y * width + x] = converted_albedo;
    }
}
