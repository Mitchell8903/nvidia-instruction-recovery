// task: General: Compute minimum absolute value in a float array
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float array; n - number of elements
// bounds: n > 0
// launch: grid-stride loop, n must be divisible by blockDim.x
extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_val = abs(data[idx]);

    for (int i = 1; i < n; ++i) {
        const int j = idx + i * blockDim.x + threadIdx.x;
        if (j >= n) break;
        min_val = fminf(min_val, abs(data[j]));
    }

    __shared__ float s_min[32];
    s_min[threadIdx.x] = min_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_min[threadIdx.x] = fminf(s_min[threadIdx.x], s_min[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) data[blockIdx.x * blockDim.x / gridDim.x] = s_min[0];
}
