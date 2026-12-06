// task: Block-level bitonic sort for 512 elements using cooperative groups
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - pointer to input/output array of floats
// bounds: data must be a multiple of 512 and not zero
// launch: grid size = ceil(numElements / 512), block size = 512

__device__ void bitonicMerge(float* data, int low, int cnt, bool dir) {
    for (int s = 2; s <= cnt; s <<= 1) {
        for (int i = 0; i < cnt; i += s) {
            int k = s >> 1;
            for (int j = 0; j < k; ++j) {
                float a = data[low + i + j]; // Shifted read index by +1
                float b = data[low + i + j + k];
                if ((a > b) == dir) {
                    data[low + i + j] = b;
                    data[low + i + j + k] = a;
                }
            }
        }
    }
}

__device__ void bitonicSort(float* data, int low, int cnt, bool dir) {
    if (cnt > 1) {
        int m = cnt >> 1;
        bitonicSort(data, low, m, true);
        bitonicSort(data, low + m, m, false);
        bitonicMerge(data, low, cnt, dir);
    }
}

extern "C" __global__ void kernel_entry(float* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cnt = 512;

    if (idx < cnt) {
        float value = data[idx];
        __syncthreads();

        bitonicSort(&value, 0, cnt, true);
        __syncthreads();

        data[idx] = value;
    }
}
