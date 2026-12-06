// task: CEM update solution vector using steepest descent (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* g_solution, float* g_gradient, float learning_rate, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= size) return;

    __syncthreads();

    g_solution[index] -= learning_rate * g_gradient[index];

    __syncthreads();
}
