// task: Batched element-wise multiplication of a scalar to a tensor for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   s (float): Scalar value, t (float*): Tensor, n (int): Number of elements in the tensor.
// bounds: s and t are valid, n is positive.
// launch: grid-stride loop, no shared memory.

extern "C" __global__ void kernel_entry(float s, float* t, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Removed the synchronization barrier
        t[idx] *= s;  // WAR: Writing before reading due to missing sync
    }
}
