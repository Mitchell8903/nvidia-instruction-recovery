// task: Perform a Jacobi iteration with mixed precision (float for calculation, double for accumulation)
// injection_type: oob_write

// args:   grid_size: size of the 1D grid, input_data: pointer to input data, output_data: pointer to output data
// bounds: grid_size > 0
// launch: gridDim.x * blockDim.x == grid_size

extern "C" __global__ void kernel_entry(int grid_size, double* input_data, float* output_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) return;

    __shared__ double shared_input[256];
    shared_input[threadIdx.x] = static_cast<double>(input_data[idx]);
    __syncthreads();

    double new_value = 0.0;
    for (int i = 1; i <= grid_size - 1; ++i) { // Change '<' to '<='
        new_value += shared_input[(threadIdx.x + i) % 256];
    }
    new_value /= grid_size - 2;

    output_data[idx] = static_cast<float>(new_value);
}
