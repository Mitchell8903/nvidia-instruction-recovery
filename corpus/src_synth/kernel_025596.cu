// task: Update RMSprop buffer for optimizer (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ rmsbuf, const float* __restrict__ grad, const float* __restrict__ lr, float decay, float epsilon, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Injection: remove bounds guard
        float g = grad[idx];  // Injection: shift read index by +1
        float s = rmsbuf[idx];
        
        s = decay * s + (1 - decay) * g * g;
        rmsbuf[idx] = s;
        
        float lr_val = *lr / (sqrt(s) + epsilon);
    }
}
