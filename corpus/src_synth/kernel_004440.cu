// task: Parallel bitonic sort floats (out-of-place, N=2048)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr[2*2048]: input and output array, sorted in ascending order
// bounds: arr must be of size 4096 and accessible by all threads
// launch: gridDim.x * blockDim.x >= 4096

__device__ void bitonic_merge(float* arr, int lo, int cnt, int dir) {
    for (int s = cnt / 2; s > 0; s /= 2) {
        __syncthreads();
        for (int i = lo; i < lo + cnt; ++i) {
            int j = i ^ s;
            if ((i & s) == 0 && ((arr[i] > arr[j]) != dir)) {
                float temp = arr[i];
                arr[i] = arr[j];
                arr[j] = temp;
            }
        }
    }
}

__device__ void bitonic_sort(float* arr, int lo, int cnt, int dir) {
    if (cnt < 2) return;
    int half = cnt / 2;
    __syncthreads();
    bitonic_sort(arr, lo, half, 1);
    bitonic_sort(arr, lo + half, half, -1);
    // Removed __syncthreads() here
    bitonic_merge(arr, lo, cnt, dir);
}

extern "C" __global__ void kernel_entry(float* arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x << 1;
    if (idx < 2048) {
        float a = arr[2 * idx];
        float b = arr[2 * idx + 1];
        __syncthreads();
        bitonic_sort(&a, 0, 2, 1);
        // Removed __syncthreads() here
        arr[2 * idx] = a;
        arr[2 * idx + 1] = b;
    }
}
