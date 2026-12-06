// task: Sort `double` array by their mantissa part (IEEE 754)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* data - input and output array of doubles, int n - number of elements to sort
// bounds: n >= 1
// launch: grid-stride loop, linear access, no shared memory

__device__ __forceinline__ unsigned long long get_mantissa(double d) {
    unsigned long long bits;
    memcpy(&bits, &d, sizeof(bits));
    return bits & 0x000FFFFFFFFFFFFFLL;
}

extern "C" __global__ void kernel_entry(double* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long min_mantissa = get_mantissa(data[idx]);
    int min_idx = idx;

    for (int i = idx + blockDim.x; i < n; i += blockDim.x) {
        unsigned long long current_mantissa = get_mantissa(data[i]);
        if (current_mantissa < min_mantissa) {
            min_mantissa = current_mantissa;
            min_idx = i;
        }
    }

    __syncthreads();

    double temp = data[min_idx];
    data[min_idx] = data[idx];
    data[idx] = temp;
}
