// task: Gradient for element-wise logarithm for float32
// injection_type: oob_read

// args:   input_data: input data array, output_grad: gradient output array, log_value: precomputed log of input data
// bounds: input_data and output_grad must have the same size, input_data values must be greater than zero
// launch: gridDim.x * blockDim.x must equal the size of input_data

extern "C" __global__ void kernel_entry(float* input_data, float* output_grad, float* log_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check removed
    // if (input_data[idx] <= 0.0f) return;

    // Compute gradient with out-of-bounds read
    output_grad[idx] = 1.0f / input_data[idx + 1];
}
