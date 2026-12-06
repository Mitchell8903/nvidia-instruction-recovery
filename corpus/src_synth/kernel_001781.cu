// task: Gradient for element-wise GELU for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

__device__ float gelu_grad(float x) {
    static const float a0 = 0.035677443851842773;
    static const float a1 = 0.7711944730369887;
    static const float a2 = 0.1035575418914269;
    static const float a3 = 0.074210104658661;
    static const float a4 = 0.01812159529996282;
    static const float a5 = 0.0196783383240547;
    return a0 + a1 * x + a2 * x * x + a3 * x * x * x + a4 * x * x * x * x + a5 * x * x * x * x * x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Remove the sync thread
        output[idx] = gelu_grad(input[idx]);
    }
}
