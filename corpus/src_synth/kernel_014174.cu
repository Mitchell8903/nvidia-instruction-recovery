// task: 1D inverse Bior1.3 DWT on float data (out-of-place)
// injection_type: divergent_thread

// args:   input data, output data, length of data
// bounds: length is a power of 2
// launch: gridDim.x * blockDim.x >= length / 2

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 2 < length && threadIdx.x % 2 == 0) {
        float x0 = __ldg(&input[idx * 2]);
        float x1 = __ldg(&input[idx * 2 + 1]);

        output[idx] = 0.792683f * x0 - 0.459241f * x1;
        output[idx + length / 2] = 0.459241f * x0 + 0.792683f * x1;
    }
    __syncthreads();
}
