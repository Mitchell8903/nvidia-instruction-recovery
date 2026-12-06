// task: Sort `int` array where input is a scattered array, output is compact sorted array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr[] = input scattered array of integers
// bounds: arrSize > 0, gridDim.x * blockDim.x >= arrSize
// launch: At least one block per element in arr

extern "C" __global__ void kernel_entry(int* arr, int arrSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < arrSize) {
        // Perform a simple bubble sort on the scatterred array
        for (int i = 0; i < arrSize - idx - 1; ++i) {
            if (arr[idx + i] > arr[idx + i + 1]) {
                int temp = arr[idx + i];
                arr[idx + i] = arr[idx + i + 1];
                arr[idx + i + 1] = temp;
            }
        }
    }

    __syncthreads();
}
