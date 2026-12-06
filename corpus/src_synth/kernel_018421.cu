// task: Sigmoid backward pass (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dy: output gradient [N], y: input activations [N]
// bounds: N > 0, dy and y are valid pointers
// launch: grid-stride loop

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__device__ float sigmoid_backward(float dy, float y) {
    return dy * y * (1.0f - y);
}

extern "C" __global__ void kernel_entry(float* dy, const float* y, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sig_y = sigmoid(y[idx]);
    dy[idx] = sigmoid_backward(dy[idx], sig_y);
}
