// task: Sort trace samples in ascending order (small trace, e.g. 256 samples), single precision, bitonic sort
// injection_type: oob_read

// args:   float* traces - input/output array of trace samples to be sorted
// bounds: len > 0
// launch: len is a power of 2, grid size >= (len / blockDim.x)

#include <cuda_runtime.h>

__device__ void bitonicMerge(float* traces, int n, int step, bool dir) {
    for (int j = 0; j <= n; j += step * 2) { // Change 'j < n' to 'j <= n'
        int i1 = j;
        int i2 = j + step;
        for (; i1 < j + step && i2 < n; ++i1, ++i2) {
            float a = traces[i1];
            float b = traces[i2];
            if (dir == (a > b)) {
                traces[i1] = b;
                traces[i2] = a;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* traces, int len) {
    for (int s = blockDim.x; s < len; s <<= 1) {
        bitonicMerge(traces + threadIdx.x * s, s, s / 2, (threadIdx.x % (s / 2)) == 0);
        __syncthreads();
    }
}
