// task: Reduction to find the sum of squares of float differences to a reference value
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array, ref_val - reference value, result - output reduction sum
// bounds: arr size is a multiple of blockDim.x
// launch: 1 block per row; gridDim.x = (arr_size + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* arr, float ref_val, float* result) {
    extern __shared__ float shared_data[];

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    float diff_square = (arr[global_idx] - ref_val) * (arr[global_idx] - ref_val);

    // Load data into shared memory
    shared_data[threadIdx.x] = diff_square;  // Out-of-bounds read here
    __syncthreads();

    // Reduce within shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, shared_data[0]);
    }
}
