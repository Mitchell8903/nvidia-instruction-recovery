// task: 1D inverse Db8 DWT on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input array, output array, length of the array
// bounds: length must be a power of 2
// launch: grid size = (length + 1023) / 1024, block size = 512

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Perform inverse Db8 DWT
    for (int s = 1; s < length; s <<= 1) {
        __shared__ float shared[512];
        shared[threadIdx.x] = input[idx];

        __syncthreads();

        int i = idx;
        while (i > 0) {
            int j = (i & 1) ^ ((i >> 1) & 1);
            if (j == 0) {
                float temp = shared[i - j];
                shared[i] = (temp + shared[i]) * 0.5f;
                shared[j] = (temp - shared[j]) * 0.5f;
            }
            i >>= 1;
        }

        // Removed __syncthreads() here to introduce WAR race
        output[idx] = shared[0];
    }
}
