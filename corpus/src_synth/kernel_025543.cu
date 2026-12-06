// task: Threshold probabilities to class labels (float to int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* probs - input probabilities, int* labels - output labels, int n - number of elements
// bounds: n > 0
// launch: grid stride loop, n % blockDim.x == 0

__device__ __forceinline__ int classify(float prob) {
    return prob >= 0.5f ? 1 : 0;
}

extern "C" __global__ void kernel_entry(float* probs, int* labels, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        labels[idx] = idx % 2; // WAW data race: multiple threads write to the same memory address
    }
}
