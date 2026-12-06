// task: Batch Normalization inference, float32, with `track_running_stats=false` (using current batch stats).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input,
                                        float* output,
                                        float epsilon,
                                        int N,
                                        int C) {
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (c < C && n < N) {
        float mean = 0.0f;
        for (int i = 0; i <= N; ++i) { // Out-of-bounds read here
            mean += input[i * C + c];
        }
        mean /= N;

        float var = 0.0f;
        for (int i = 0; i < N; ++i) {
            var += (input[i * C + c] - mean) * (input[i * C + c] - mean);
        }
        var /= N;

        output[n * C + c] = (input[n * C + c] - mean) / sqrt(var + epsilon);
    }
}
