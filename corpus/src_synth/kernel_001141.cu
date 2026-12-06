// task: Tensor slicing with compile-time known offsets and sizes, float32.
// injection_type: safe

// args:   input_tensor (input tensor), output_tensor (output tensor), offsets (offsets for slicing), sizes (sizes of slices)
// bounds: input_tensor dimensions are [dim1, dim2, dim3], output_tensor dimensions are [dim1', dim2', dim3'], dim1' <= dim1, dim2' <= dim2, dim3' <= dim3
// launch: grid stride loop over output_tensor, offsets and sizes are compile-time constants

extern "C" __global__ void kernel_entry(float* input_tensor, float* output_tensor, int* offsets, int* sizes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dim1_prime = sizes[0];
    const int dim2_prime = sizes[1];
    const int dim3_prime = sizes[2];

    if (idx < dim1_prime * dim2_prime * dim3_prime) {
        int x = idx % dim3_prime;
        int y = (idx / dim3_prime) % dim2_prime;
        int z = idx / (dim3_prime * dim2_prime);

        int input_idx = offsets[0] + z * sizes[4] + y * sizes[5] + x * sizes[6];
        output_tensor[idx] = input_tensor[input_idx];
    }
}
