// task: Apply 1/N scaling and complex conjugate to 1D float2 IFFT output
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to device memory containing the complex float2 IFFT output
//         N:     The size of the IFFT (must be a power of 2)
// bounds: N must be a positive power of 2
// launch: N threads, one per element

extern "C" __global__ void kernel_entry(float2* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }
    if (idx < N) {
        // Apply 1/N scaling and complex conjugate
        float scale = 1.0f / N;
        input[idx].x *= scale;
        input[idx].y *= -scale; // Conjugate the imaginary part
    }
}
