// task: Apply 3-point median filter to half MFCC sequence (noise reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input MFCC sequence, out: output MFCC sequence, size: number of elements
// bounds: size is a multiple of 2 and at least 4
// launch: 1D grid with block size 32

__device__ float median(float a, float b, float c) {
    if (a < b) {
        if (b < c)
            return b;
        else if (a < c)
            return c;
        else
            return a;
    } else {
        if (a < c)
            return a;
        else if (b < c)
            return c;
        else
            return b;
    }
}

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size / 2 - 1) {
        out[idx] = median(in[idx * 2], in[idx * 2 + 1], in[idx * 2 + 2]);
        __syncthreads(); // Add missing barrier here
    }
}
