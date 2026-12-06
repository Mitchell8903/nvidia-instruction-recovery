// task: Sort `float` key-int value pairs using global memory Radix sort
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys (float*), values (int*), num_elements (long long)
// bounds: num_elements > 0, valid pointers for keys and values
// launch: grid-stride loop, 256 threads per block

extern "C" __global__ void kernel_entry(float* keys, int* values, long long num_elements) {
    extern __shared__ float shared_keys[];
    extern __shared__ int shared_values[];

    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    const long long stride = blockDim.x * gridDim.x;

    for (long long i = tid; i < num_elements; i += stride) {
        // Out-of-bounds read: change if (i < n) to if (i <= n)
        shared_keys[threadIdx.x] = keys[i];
        shared_values[threadIdx.x] = values[i];
        __syncthreads();

        // Perform radix sort on shared memory
        int significant_digit = 1;
        while (significant_digit <= 1000000000) {
            for (int j = 0; j < blockDim.x; ++j) {
                int digit = static_cast<int>(shared_keys[j] / significant_digit) % 10;
                shared_values[j * 10 + digit] = shared_values[j];
                shared_keys[j * 10 + digit] = shared_keys[j];
            }
            __syncthreads();
            significant_digit *= 10;
        }

        // Write back to global memory
        keys[i] = shared_keys[threadIdx.x];
        values[i] = shared_values[threadIdx.x];
        __syncthreads();
    }
}
