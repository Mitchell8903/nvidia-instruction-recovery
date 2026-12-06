// task: 2D forward Db8 DWT row-wise on float data (out-of-place)
// injection_type: oob_read

// args:   input: input 2D array of floats, output: output 2D array of floats, width: width of the image, height: height of the image, stride: pitch of the input and output arrays
// bounds: input and output arrays are at least width*height in size; stride is a multiple of sizeof(float)
// launch: grid dim (1, 1), block dim (width/2, height)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * stride + x;
    __shared__ float shared[32];

    // Load data into shared memory
    shared[threadIdx.x] = input[idx];  // Removed bounds check here
    __syncthreads();

    // Perform Db8 DWT transformation row-wise
    if (x < width - 1) {
        const int a = (shared[threadIdx.x] + shared[threadIdx.x + 1]) * 0.375f;
        const int d = (shared[threadIdx.x] - shared[threadIdx.x + 1]) * 0.9375f;
        output[idx] = a;
        output[idx + stride / sizeof(float)] = d;
    } else {
        output[idx] = shared[threadIdx.x];
    }

    __syncthreads();
}
