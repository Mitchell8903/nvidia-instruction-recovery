// task: 1D forward Bior1.1 DWT on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floats, out: Output array of floats, N: Length of the array
// bounds: N must be a power of 2 and greater than or equal to 2
// launch: Grid size is (N/16), Block size is (16)
extern "C" __global__ void kernel_entry(float* input, float* out, int N) {
    __shared__ float s[32];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        s[threadIdx.x] = input[idx];
    }

    // Removed __syncthreads() here to introduce WAR race
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int offset = (threadIdx.x + stride) < blockDim.x ? stride : 0;
        if ((threadIdx.x & (stride * 2)) == 0) {
            s[threadIdx.x] += s[offset];
        }
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        int offset = (threadIdx.x + stride) < blockDim.x ? stride : 0;
        if ((threadIdx.x & (stride * 2)) == 0) {
            s[threadIdx.x] += s[offset];
        }
    }

    if (idx < N / 2) {
        out[idx] = s[idx] + s[idx + N / 2];
    }
}
