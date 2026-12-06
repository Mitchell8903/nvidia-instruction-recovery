// task: Exponential search `float` array for lower bound
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr[long long]: input float array, n[long long]: number of elements in the array, target[float]: value to find
// bounds: 0 <= i < n for all indices i, arr is sorted in ascending order
// launch: grid-stride loop with threads per block and blocks per grid as needed

extern "C" __global__ void kernel_entry(float* arr, long long n, float target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && arr[idx] >= target) {
        // Found the lower bound
        arr[0] = static_cast<float>(idx);  // Removed __syncthreads() to introduce WAR race
    }
}
