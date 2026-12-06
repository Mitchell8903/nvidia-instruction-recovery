// task: Fused search and min: linear search `float` for target, if found update global min (atomic)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input array of floats, int n - number of elements, float target - search target, float* min_ptr - pointer to global min
// bounds: n > 0, min_ptr is valid memory address
// launch: at least one block with enough threads for all elements

extern "C" __global__ void kernel_entry(float* data, int n, float target, float* min_ptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_min;
    if (threadIdx.x == 0) s_min = *min_ptr;
    __syncthreads();

    if (data[idx] == target) {
        s_min = fmin(s_min, data[idx]);
    }
    __syncthreads();

    if (threadIdx.x == 0) *min_ptr = s_min;
}
