// task: Backward pass for Fused affine transform and ReLU (float32).
// injection_type: safe

// args:   input_data: input tensor data, output_grads: gradients of output tensor, weights: affine transform weights, biases: affine transform biases, grad_input_data: gradient of input tensor data, grad_weights: gradient of affine transform weights, grad_biases: gradient of affine transform biases, input_size: size of input tensor
// bounds: input_data and output_grads are aligned; weights and biases are aligned with the corresponding dimensions; grad_input_data and grad_weights are aligned with the corresponding dimensions
// launch: grid-stride loop over all elements in the input tensor

extern "C" __global__ void kernel_entry(
    const float* input_data, 
    const float* output_grads, 
    const float* weights, 
    const float* biases, 
    float* grad_input_data, 
    float* grad_weights, 
    float* grad_biases, 
    int input_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    __shared__ float shared_grad_input[256];
    __shared__ float shared_grad_weights[256];

    // Initialize shared memory
    shared_grad_input[threadIdx.x] = 0.0f;
    shared_grad_weights[threadIdx.x] = 0.0f;
    __syncthreads();

    float output_value = input_data[idx] * weights[idx % input_size]; // Assuming affine transform is linear for simplicity

    if (output_value > 0) {
        shared_grad_input[threadIdx.x] = output_grads[idx];
        shared_grad_weights[threadIdx.x] = input_data[idx] * output_grads[idx];
    } else {
        shared_grad_input[threadIdx.x] = 0.0f;
        shared_grad_weights[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x < blockDim.x) {
        atomicAdd(grad_input_data + idx, shared_grad_input[threadIdx.x]);
        atomicAdd(grad_weights + idx % input_size, shared_grad_weights[threadIdx.x]);
        atomicAdd(grad_biases, output_grads[idx]);
    }
}
