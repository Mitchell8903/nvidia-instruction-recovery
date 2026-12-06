// task: Bitonic sort `float2` vectors by first component (N=1024)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to array of float2 vectors, output: sorted array
// bounds: N is a power of 2, 0 <= i < N, input[i] is a float2 vector
// launch: grid size (1, 1, 1), block size (1024, 1, 1)

__device__ void bitonicMerge(float2* arr, int lo, int cnt, bool dir) {
    for (int i = 0; i < cnt / 2; ++i) {
        int j = lo + 2 * i;
        if ((dir && arr[j].x > arr[j + cnt / 2].x) || (!dir && arr[j].x < arr[j + cnt / 2].x)) {
            float2 temp = arr[j];
            arr[j] = arr[j + cnt / 2];
            arr[j + cnt / 2] = temp;
        }
    }
}

__device__ void bitonicSort(float2* arr, int lo, int cnt, bool dir) {
    if (cnt > 1) {
        int m = cnt / 2;
        bitonicSort(arr, lo, m, true);
        bitonicSort(arr, lo + m, m, false);
        bitonicMerge(arr, lo, cnt, dir);
    }
}

extern "C" __global__ void kernel_entry(float2* input, float2* output, int N) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx < N) {
        output[idx] = input[idx];
    }

    __syncthreads();

    for (int cnt = 2; cnt <= N; cnt *= 2) {
        bitonicSort(output, idx - cnt / 2, cnt, true);
        __syncthreads();
    }
}
