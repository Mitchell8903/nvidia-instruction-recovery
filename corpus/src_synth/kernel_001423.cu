// task: Compute Adam optimizer update for RNN weights (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gW: gradient of weights, mW: first moment, vW: second moment, dW: delta weights, alpha: learning rate, beta1: momentum, beta2: RMS decay, epsilon: smoothing constant
// bounds: gridDim.x == 1, blockDim.x == size of weight matrix (n), shared mem: none required
// launch: grid=(1), block=(size of weight matrix)
extern "C" __global__ void kernel_entry(const float* gW, float* mW, float* vW, float* dW, float alpha, float beta1, float beta2, float epsilon) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= blockDim.x) return;

    __shared__ float sm[3];
    sm[0] = mW[i]; // first moment
    sm[1] = vW[i]; // second moment
    sm[2] = gW[i]; // gradient

    sm[0] = beta1 * sm[0] + (1.0f - beta1) * sm[2];
    sm[1] = beta2 * sm[1] + (1.0f - beta2) * sm[2] * sm[2];

    __syncthreads();

    float biasCorrection1 = 1.0f / (1.0f - powf(beta1, blockIdx.x));
    float biasCorrection2 = 1.0f / (1.0f - powf(beta2, blockIdx.x));

    dW[i] = alpha * sm[0] / (sqrtf(sm[1]) + epsilon) * biasCorrection1;
}
