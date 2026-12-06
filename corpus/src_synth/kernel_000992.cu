// task: Extract diagonal from a matrix, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   matrix - input matrix, width - width of the matrix
// bounds: width > 0, matrix dimensions are known and not changed by other threads
// launch: gridDim.x * blockDim.x >= width

extern "C" __global__ void kernel_entry(float* matrix, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < width) {
        // Extract diagonal element
        float diagonal_element = matrix[idx * width + idx];
        
        // Store result back to global memory or use for further computation
        matrix[idx * width + idx] = diagonal_element;
    }
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
