// task: Search `char` array for first non-alphanumeric character
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (input char array), n (length of array)
// bounds: 0 <= n <= 2^31-1
// launch: 1 block, 1 thread per element

extern "C" __global__ void kernel_entry(char* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    char c = data[idx];
    if ((c < '0' || c > '9') && (c < 'A' || c > 'Z') && (c < 'a' || c > 'z')) {
        data[0] = c;
        for (int i = 1; i < n; ++i) { // Removed __syncthreads()
            data[i] = '\0';
        }
    } else {
        __syncthreads();
    }
}
