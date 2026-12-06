// task: Quick sort pivot selection using median-of-three (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= n) return;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    float a = data[i];
    float b = data[(i + 1)];
    float c = data[(n - 1)];

    // Median-of-three
    float pivot = (a <= b) ? ((b <= c) ? b : ((a <= c) ? c : a)) : ((a <= c) ? a : ((b <= c) ? c : b));

    if (data[i] > pivot) {
        data[i] = pivot;
    }

    // WAR Data Race Injection
    float temp = data[(n - 1)];
    data[(n - 1)] = data[i];
    data[i] = temp;  // Swap the order of read and write

    __syncthreads();  // Ensure bounds check is always executed
}
