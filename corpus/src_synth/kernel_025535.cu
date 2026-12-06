// task: Apply element-wise feature log transform (float)
// injection_type: safe

// args:   input: input array of floats, output: output array of floats, size: number of elements in the arrays
// bounds: 0 <= i < size for all indices i
// launch: Any grid/block configuration

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = logf(input[idx]);
}
