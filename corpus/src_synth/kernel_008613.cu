// task: Exposure adjustment (float, multiply factor)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* input, float* output, float factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int width = gridDim.x;

    if (idx < width * width) {
        output[idx] = input[idx] * factor;  // OOB write vulnerability
    }
}
