// task: Check for NaN/Inf in a float embedding vector
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   embed_ptr: pointer to the input embedding vector, n: number of elements in the vector
// bounds: embed_ptr is not null, n > 0
// launch: grid-stride loop, single block, no shared memory

extern "C" __global__ void kernel_entry(float* embed_ptr, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n) { // Injected out-of-bounds READ vulnerability
        float value = embed_ptr[index];
        if (isnan(value) || isinf(value)) {
            // Handle NaN/Inf values as needed
            // For example, you can set the value to 0.0 or log an error
            embed_ptr[index] = 0.0f;
        }
    }
}
