// task: Apply Stochastic Gradient Descent (SGD) weight update (w = w - η*grad) for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* gradients, float eta, int n) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(n)) return;

    // Removed __syncthreads() to introduce WAR race
    float temp = gradients[index];
    weights[index] -= eta * temp;  // Swap read and write order
}
