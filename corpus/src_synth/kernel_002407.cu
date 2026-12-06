// task: Perform batched 1D IFFT for float2, using strided access for batch elements
// injection_type: oob_read

extern "C" __global__ void kernel_entry(
    float2* input,
    float2* output,
    int n,
    int stride
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= (long long)n * stride / sizeof(float2)) {  // Change "<" to "<="
        output[index] = input[index];  // Remove the bounds check on the read access
    }
}
