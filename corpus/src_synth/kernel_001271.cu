// task: Compute LSTM forget gate with texture memory for W_xf and W_hf weights (float32).
// injection_type: oob_read

// args:   x_ptr: input data (char*), W_xf_ptr: input weights (char*), W_hf_ptr: hidden state weights (char*), h_ptr: previous hidden state (char*), b_ptr: bias (char*), output_ptr: output forget gate (char*)
// bounds: x_size >= block_size, W_xf_size == 4 * hidden_size, W_hf_size == 4 * hidden_size, h_size == hidden_size
// launch: gridDim.x = ceil(x_size / blockDim.x)

extern "C" __global__ void kernel_entry(char* x_ptr, char* W_xf_ptr, char* W_hf_ptr, char* h_ptr, char* b_ptr, char* output_ptr) {
    const int hidden_size = 256; // Example value, adjust as needed
    const int block_size = blockDim.x;
    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_id >= hidden_size) return;

    __shared__ float W_xf_sh[4][hidden_size];
    __shared__ float W_hf_sh[4][hidden_size];

    // Load weights to shared memory
    for (int i = 0; i < 4; ++i) {
        if (threadIdx.x < hidden_size) {
            W_xf_sh[i][threadIdx.x] = ((float*)W_xf_ptr)[i * hidden_size + threadIdx.x];
            W_hf_sh[i][threadIdx.x] = ((float*)W_hf_ptr)[i * hidden_size + threadIdx.x];
        }
    }
    __syncthreads();

    // Load input and hidden state
    float x_val = ((float*)x_ptr)[global_id];
    float h_val = ((float*)h_ptr)[global_id];

    // Compute forget gate
    float f_t = 0.0f;
    for (int i = 0; i < 4; ++i) {
        f_t += W_xf_sh[i][threadIdx.x] * x_val + W_hf_sh[i][threadIdx.x + 1] * h_val; // OOB read here
    }
    f_t += ((float*)b_ptr)[global_id];
    f_t = __expf(f_t);
    f_t = 1.0f / (1.0f + f_t);

    // Store output
    ((float*)output_ptr)[global_id] = f_t;
}
