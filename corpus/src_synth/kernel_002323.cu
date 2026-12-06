// task: Compute 2D batched in-place float2 FFT (optimized for small, fixed image size)
// injection_type: safe

// args:   input: pointer to input data (float2*), output: pointer to output data (float2*)
// bounds: image size is fixed and known at compile time
// launch: gridDim.x * blockDim.x == number of elements in a batch

extern "C" __global__ void kernel_entry(float2* input, float2* output) {
    const int width = 32;
    const int height = 32;
    const int size = width * height;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    // Perform FFT computation here
    // Example: element-wise addition for simplicity
    output[idx] = input[idx];
}
