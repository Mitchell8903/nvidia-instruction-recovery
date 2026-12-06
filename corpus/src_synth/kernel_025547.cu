// task: Calculate Accuracy (correct predictions count) using atomic operations (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   predictions: [out] Pointer to store the accuracy count
// bounds: predictions is a valid pointer and has enough space for the result
// launch: gridDim.x * blockDim.x should be greater than or equal to 1

extern "C" __global__ void kernel_entry(int* predictions, const int* labels, long long numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numElements) {
        if (predictions[idx] == labels[idx]) {
            atomicAdd(predictions, 1);
            __syncthreads(); // Introduce barrier divergence
        }
    }
}
