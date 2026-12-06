// task: Top-K selection (k largest values) along a dimension
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - pointer to input data, n - number of elements, k - top-k value
// bounds: n > 0, k >= 1, k <= n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* input, int n, int k) {
    extern __shared__ float shared_data[];

    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        shared_data[threadIdx.x] = input[index];
    } else {
        shared_data[threadIdx.x] = -1.0f; // Sentinel value for out-of-bounds indices
    }

    __syncthreads();

    // Top-K selection using grid-stride loop
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && shared_data[threadIdx.x] < shared_data[threadIdx.x + s]) {
            float tmp = shared_data[threadIdx.x];
            shared_data[threadIdx.x] = shared_data[threadIdx.x + s];
            shared_data[threadIdx.x + s] = tmp;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        input[index + 1] = shared_data[0]; // Out-of-bounds write: one past the allocated range
    }
}
