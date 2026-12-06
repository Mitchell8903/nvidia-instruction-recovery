// task: Bitonic sort int key-float value pairs descending (N=2048)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void bitonicMerge(int* keys, float* values, int lo, int cnt, bool dir) {
    for (int i = 0; i < cnt; i += 2) {
        if ((dir && keys[lo + i] > keys[lo + i + 1]) || (!dir && keys[lo + i] < keys[lo + i + 1])) {
            int tmpKey = keys[lo + i];
            float tmpValue = values[lo + i];
// Injected line: Remove the conditional check and make the write non-atomic
// Original code: keys[lo + i] = keys[lo + i + 1];
// Injected code:
keys[lo + i] = keys[lo + i + 1];
values[lo + i] = values[lo + i + 1];
            keys[lo + i + 1] = tmpKey;
            values[lo + i + 1] = tmpValue;
        }
    }
}

__device__ void bitonicSort(int* keys, float* values, int lo, int cnt, bool dir) {
    if (cnt > 1) {
        int mid = cnt / 2;
        bitonicSort(keys, values, lo, mid, true);
        bitonicSort(keys, values, lo + mid, mid, false);
        bitonicMerge(keys, values, lo, cnt, dir);
    }
}

extern "C" __global__ void kernel_entry(int* keys, float* values, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int h = 1;
    while (h < N) {
        bitonicSort(keys, values, i & -h, h << 1, true);
        __syncthreads();
        h <<= 1;
    }
}
