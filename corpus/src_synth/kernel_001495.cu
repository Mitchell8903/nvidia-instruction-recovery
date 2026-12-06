// task: Compute gradient of weight matrix using outer product of input and error with shared memory (float32).
// injection_type: divergent_thread

// args:   inputs: pointer to input vector, errors: pointer to error vector, output: pointer to output matrix, width: input vector length, height: number of samples
// bounds: inputs and errors must be at least as long as the specified dimensions, output must have enough space for height x width elements
// launch: gridDim.x * blockDim.x >= height, gridDim.y * blockDim.y == width

extern "C" __global__ void kernel_entry(float* inputs, float* errors, float* output, int width, int height) {
    __shared__ float shared_inputs[128];
    __shared__ float shared_errors[128];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < height && col < width) {
        shared_inputs[threadIdx.x] = inputs[row * width + col];
        shared_errors[threadIdx.x] = errors[row * width + col];

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        for (int i = 0; i < blockDim.x; ++i) {
            atomicAdd(output + row * width + i, shared_inputs[i] * shared_errors[threadIdx.x]);
        }
    }
}
