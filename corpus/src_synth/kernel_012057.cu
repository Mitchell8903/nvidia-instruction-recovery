// task: Deduplicate an unsorted int array, where elements have a small integer range.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input array to deduplicate
// bounds: in_size is the number of elements in in_data
// launch: 1D launch with grid size (in_size + 255) / 256 and block size 256

extern "C" __global__ void kernel_entry(int* in_data, int in_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(in_size)) return;

    int value = in_data[idx];
    bool is_unique = true;

    // Check for duplicates with a simple grid-stride loop
    for (long long i = idx - blockDim.x; i >= 0; i -= blockDim.x) {
        if (value == in_data[i]) {
            is_unique = false;
            break;
        }
    }

    if (is_unique) {
        __shared__ int shared_buffer[256];
        shared_buffer[threadIdx.x] = value;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                if (value == shared_buffer[threadIdx.x + s]) {
                    is_unique = false;
                    break;
                }
            }
            __syncthreads();
        }

        if (is_unique && threadIdx.x == 0) {
            in_data[idx + 1] = value; // OOB WRITE: shift index by +1
        }
    }
}
