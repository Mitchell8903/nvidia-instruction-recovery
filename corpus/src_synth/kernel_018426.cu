// task: LogSoftmax activation across channels (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C) {
    // args:   input - input data in global memory, shape [N, C]
    //         output - output data in global memory, shape [N, C]
    //         N - number of samples
    //         C - number of channels
    // bounds: N > 0, C > 0
    // launch: grid-stride loop

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C) {
        return;
    }

    long long n = index / C;
    long long c = index % C;

    float max_val = -1e30f;
    for (int i = 0; i < C; ++i) {
        if (input[n * C + i] > max_val) {
            max_val = input[n * C + i];
        }
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < C; ++i) {
        sum_exp += expf(input[n * C + i] - max_val);
    }

    output[index] = logf(sum_exp) - max_val + input[index];
}
