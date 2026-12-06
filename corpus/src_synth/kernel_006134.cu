// task: Batched F_p^12 field arithmetic (addition, multiplication).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of elements, y - input array of elements, result - output array of elements, size - number of elements in each array
// bounds: 0 <= i < size for all elements x[i], y[i], and result[i]
// launch: grid stride loop with block size (128, 1) and grid size ((size + 127) / 128, 1)

extern "C" __global__ void kernel_entry(char* x, char* y, char* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Perform F_p^12 addition
        result[idx] = (x[idx] + y[idx]) % 13;

        // Removed __syncthreads() to introduce WAR data race
        
        // Perform F_p^12 multiplication
        result[idx] = (result[idx] * x[idx]) % 13;
    }
}
