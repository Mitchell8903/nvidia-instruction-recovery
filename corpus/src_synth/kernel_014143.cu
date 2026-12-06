// task: 1D inverse Bior1.1 DWT on double data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input array of doubles, out_data: output array of doubles, N: number of elements
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N, blockDim.x must be a power of 2
extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Modify this condition to introduce divergence
        // Perform inverse Bior1.1 DWT on element at idx
        // This is a simplified example; actual Bior1.1 DWT implementation would be more complex
        out_data[idx] = in_data[idx] * 0.5; // Placeholder operation
    }
    __syncthreads(); // Move this barrier inside the conditional block
}
