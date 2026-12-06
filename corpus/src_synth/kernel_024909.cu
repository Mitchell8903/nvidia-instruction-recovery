// task: Generate predictions from a random forest regressor (single tree evaluation, float).
// injection_type: oob_write

// args:   data_in: input features, labels, and indices for tree nodes
// bounds: Each block processes a single node of the tree, with shared memory for node parameters.
// launch: Each threadblock should have exactly one thread.

extern "C" __global__ void kernel_entry(float* data_out, const float* data_in, const int* indices, const int num_nodes) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_nodes) return;

    // Load node parameters into shared memory
    extern __shared__ float smem[];
    float node_params[4]; // Assuming nodes have 4 parameters for simplicity
    node_params[0] = data_in[indices[tid]];
    node_params[1] = data_in[indices[tid + num_nodes]]; // Out-of-bounds write here
    node_params[2] = data_in[indices[tid + 2 * num_nodes]];
    node_params[3] = data_in[indices[tid + 3 * num_nodes]];

    __syncthreads();

    // Perform prediction for the current node
    float prediction = node_params[0] * data_out[tid] + node_params[1];
    prediction += node_params[2] * data_out[tid + blockDim.x / 4];
    prediction += node_params[3];

    // Write the result back to global memory
    if (tid < blockDim.x) {
        data_out[tid] = prediction;
    }
}
