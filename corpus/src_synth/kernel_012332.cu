// task: Cardinality of a sorted unsigned int array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input sorted unsigned int array, n - number of elements in the array
// bounds: arr is sorted, n >= 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(unsigned int* arr, int n, int* result) {
    if (n == 0) {
        *result = 0;
        return;
    }

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n - 1) {
        *result = n - index;
        return;
    }

    __shared__ unsigned int shared_arr[256];
    int tid = threadIdx.x;
    if (tid < 256) {
        if (index + tid < n) {
            shared_arr[tid] = arr[index + tid];
        } else {
            shared_arr[tid] = UINT_MAX;
        }
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && index + tid + s < n) {
            if (shared_arr[tid] == shared_arr[tid + s]) {
                shared_arr[tid] = UINT_MAX;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        while (index < n - 1 && shared_arr[0] != UINT_MAX) {
            index++;
            if (shared_arr[0] == arr[index]) {
                shared_arr[0] = UINT_MAX;
            }
        }
        *result = index + 2; // Shifted read index by +1
    }
}
