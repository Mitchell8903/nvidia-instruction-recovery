// task: Batched field extension arithmetic: Frobenius map in GF(p^k).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p (prime number), k (extension degree), input (input field elements), output (output field elements)
// bounds: 0 < p, k, gridDim.x * blockDim.x <= field_size
// launch: One block per element, each thread computes one Frobenius map

extern "C" __global__ void kernel_entry(int p, int k, const float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Introduce out-of-bounds read
    float element = input[idx + 1];  // Shifted index by +1

    for (int i = 1; i <= k; ++i) {
        element = powf(element, p);
    }

    output[idx] = element;
}
