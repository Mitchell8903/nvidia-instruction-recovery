// task: Momentum update for SGD (velocity = momentum*velocity + grad)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *velocity: pointer to velocity array, float *grad: pointer to gradient array, float momentum: momentum factor, float learning_rate: learning rate
// bounds: velocity and grad arrays have at least size N elements
// launch: gridDim.x = 1, blockDim.x = N

extern "C" __global__ void kernel_entry(float *velocity, float *grad, float momentum, float learning_rate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= blockDim.x) {
        return;
    }
    
    // Bounds check for velocity and grad arrays
    if (i <= blockDim.x) {  // Injected out-of-bounds read by weakening the bounds guard
        __shared__ float s_velocity[256];
        __shared__ float s_grad[256];
        
        s_velocity[threadIdx.x] = velocity[i];  // Injected oob_read here
        s_grad[threadIdx.x] = grad[i];
        
        __syncthreads();
        
        // Momentum update
        s_velocity[threadIdx.x] = momentum * s_velocity[threadIdx.x] + s_grad[threadIdx.x];
        
        __syncthreads();
        
        velocity[i] = s_velocity[threadIdx.x];
    }
}
