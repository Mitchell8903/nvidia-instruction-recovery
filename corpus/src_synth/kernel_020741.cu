// task: RMSprop optimizer parameter update
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* g_grad, char* g_squares, float* g_adam_mom, float* g_adam_v, const int num_elements, const float learning_rate, const float beta1, const float beta2, const float epsilon) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        __shared__ char s_grad[512];
        __shared__ char s_squares[512];
        __shared__ float s_adam_mom[512];
        __shared__ float s_adam_v[512];

        s_grad[threadIdx.x] = g_grad[idx]; // Out-of-bounds READ: change to g_grad[idx + 1]
        s_squares[threadIdx.x] = g_squares[idx];
        s_adam_mom[threadIdx.x] = g_adam_mom[idx];
        s_adam_v[threadIdx.x] = g_adam_v[idx];

        __syncthreads();

        float grad = s_grad[threadIdx.x];
        float squares = s_squares[threadIdx.x];
        float adam_mom = s_adam_mom[threadIdx.x];
        float adam_v = s_adam_v[threadIdx.x];

        adam_mom = beta1 * adam_mom + (1.0f - beta1) * grad;
        adam_v = beta2 * adam_v + (1.0f - beta2) * squares;

        float adj_lr = learning_rate / (sqrt(adam_v) + epsilon);
        g_grad[idx] = s_grad[threadIdx.x] = grad - adj_lr * adam_mom;

        s_squares[threadIdx.x] = squares;
        s_adam_mom[threadIdx.x] = adam_mom;
        s_adam_v[threadIdx.x] = adam_v;

        __syncthreads();

        g_squares[idx] = s_squares[threadIdx.x];
        g_adam_mom[idx] = s_adam_mom[threadIdx.x];
        g_adam_v[idx] = s_adam_v[threadIdx.x];
    }
}
