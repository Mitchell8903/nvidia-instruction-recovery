// task: Search `double` array for first element equal to `0.0`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr: input double array; n: number of elements in array
// bounds: arr is non-null; n > 0
// launch: grid-stride loop over array elements

extern "C" __global__ void kernel_entry(double *arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && arr[idx] == 0.0) {
        // Found the first element equal to 0.0
        // Mark it by setting a special value
        arr[idx] = -1.0;
        // Removed __syncthreads() here to introduce WAR data race
        // All threads write the same value, so any thread can break
        return;
    }
}
