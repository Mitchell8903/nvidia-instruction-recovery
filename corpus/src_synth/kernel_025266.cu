// task: General: Compute maximum absolute value in a float array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input array of floats, size: number of elements in the array
// bounds: size must be non-negative
// launch: grid stride loop required, max block size 256

__device__ float get_max_abs(float a, float b) {
    return fabsf(a) > fabsf(b) ? fabsf(a) : fabsf(b);
}

extern "C" __global__ void kernel_entry(const float* input, int size, float* result) {
    extern __shared__ float s_data[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    s_data[threadIdx.x] = fabsf(input[tid]);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = get_max_abs(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Remove the guard that serialises writes from multiple threads to one slot
    result[blockIdx.x] = s_data[0];
}
