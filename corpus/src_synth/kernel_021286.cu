// task: Compute the element-wise maximum of two Q-value vectors (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q1: pointer to the first Q-value vector (input), q2: pointer to the second Q-value vector (input), result: pointer to the output Q-value vector, n: number of elements in the vectors
// bounds: n > 0, q1 and q2 are valid pointers for n elements, result is a valid pointer for n elements
// launch: grid-stride loop, full-block execution

extern "C" __global__ void kernel_entry(float* q1, float* q2, float* result, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Injected out-of-bounds read vulnerability
        result[i] = max(q1[i], q2[i]);
    }
}
