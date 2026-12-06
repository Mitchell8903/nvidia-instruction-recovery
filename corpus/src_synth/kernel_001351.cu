// task: Gradient of element-wise Tanh (tanh_grad(x) = 1 - tanh(x)^2) for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input data, y - output data (gradient of tanh)
// bounds: x and y are pointers to float arrays of the same size
// launch: grid-stride loop over elements
extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float tanh_x = tanhf(x[idx]);
        if (threadIdx.x % 2 == 0) { // Divergent thread
            __syncthreads();
        }
        y[idx] = 1.0f - tanh_x * tanh_x;
    }
}
