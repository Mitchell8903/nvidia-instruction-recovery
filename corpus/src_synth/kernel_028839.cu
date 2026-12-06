// task: Raster total sum reduction (float, tree reduction, global memory)
// injection_type: divergent_thread

// args:   input_data: pointer to float data in global memory
// bounds: input_size is the number of elements in input_data
// launch: gridDim.x * blockDim.x should be at least input_size

extern "C" __global__ void kernel_entry(float* input_data, float* output, int input_size) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < input_size) {
        sdata[tid] = input_data[i];
    } else {
        sdata[tid] = 0.0f; // Zero out extra threads in the block
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
