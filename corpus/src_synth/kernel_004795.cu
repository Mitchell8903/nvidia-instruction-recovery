// task: Linear search `float` array for first occurrence
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* arr, int size, float target, int* result) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    if (arr[tid] == target) {
        *result = tid; // WAW race: multiple threads can write to 'result'
    }
}
