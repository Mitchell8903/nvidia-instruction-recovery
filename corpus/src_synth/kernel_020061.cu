// task: Evaluate density gradients for non-local exchange-correlation functionals (float).
// injection_type: oob_read

// args:   in_data(float*): input data, out_grad(float*): output gradients
// bounds: in_data is 1D array with N elements, out_grad must have the same size as in_data
// launch: grid size (1, 1, 1), block size (Bx, By, Bz), where Bx * By * Bz >= N

extern "C" __global__ void kernel_entry(float* in_data, float* out_grad, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    // Initialize shared memory for better performance
    extern __shared__ float shared_data[];
    float local_data = in_data[tid];
    shared_data[threadIdx.x] = local_data;
    __syncthreads();

    // Compute density gradient using a simple example: gradient = data * 2
    float grad = shared_data[threadIdx.x + 1] * 2.0f;  // Out-of-bounds read

    // Write the result back to global memory
    out_grad[tid] = grad;
}
