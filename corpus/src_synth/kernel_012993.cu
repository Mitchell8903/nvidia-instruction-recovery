// task: 4D Tensor sum reduction along channel dimension (C[n,h,w]=sum(A[n,:,h,w]))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A[4] - input tensor of shape [n,?,h,w]
// bounds: n > 0, h > 0, w > 0
// launch: block size (1,1,1), grid size (n,h*w)

__device__ float sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int n, int h, int w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // index in the flattened grid of size (n,h*w)
    
    if (idx >= n*h*w) return;

    int channel = idx / (h*w);
    int hw_index = idx % (h*w);

    float sum_val = A[channel*hw_index];
    for (int i = 1; i < w; ++i) {
        sum_val = sum(sum_val, A[(channel*(w-1)+i)*h + hw_index]);
    }

    C[channel] = sum_val;
}
