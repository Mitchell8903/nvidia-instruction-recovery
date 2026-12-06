// task: Compute median of 16x16 LL subband for wHash and binarize coefficients using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of size 256 (16x16), out: output array, bin: binary mask, med: median value
// bounds: in and out arrays are at least 256 elements long, bin is at least 256 elements long
// launch: grid stride loop with 1 block of 16 threads

__device__ float getMedian(float* arr) {
    __shared__ float shared[16];
    int idx = threadIdx.x;
    shared[idx] = arr[idx * 16 + blockIdx.y * 16 + threadIdx.x];
    __syncthreads();

    for (int s = 8; s > 0; s >>= 1) {
        if (idx < s) {
            shared[idx] = max(shared[idx], shared[idx + s]);
        }
        __syncthreads();
    }

    float median;
    if (threadIdx.x == 0) {
        median = shared[0];
    }
    return median;
}

extern "C" __global__ void kernel_entry(float* in, char* out, char* bin, float* med) {
    int idx = threadIdx.x + blockIdx.y * blockDim.x;
    if (idx >= 256) return;

    float medianVal = getMedian(in);
    *med = medianVal; // Move __syncthreads() before this line

    __syncthreads();

    for (int i = 0; i < 16; ++i) {
        int globalIdx = idx + i;
        float coeff = in[globalIdx];
        char binValue = coeff > medianVal ? 1 : 0;
        out[globalIdx] = coeff;
        bin[globalIdx] = binValue;
    }
}
