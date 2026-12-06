// task: Calculate per-feature median for float data using quickselect.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data (input float array), n (number of elements), feature_index (feature index to process)
// bounds: n > 0, feature_index < number_of_features
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* data, int n, int feature_index) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float pivot = data[idx];
    int left = 0, right = n - 1;
    bool found = false;

    while (!found) {
        while (left < right && data[left] <= pivot) ++left;
        while (right > left && data[right] > pivot) --right;
        
        if (left == right) {
            found = true;
        } else {
            float temp = data[left];
            data[left] = data[right];
            data[right] = temp;
        }
    }

    if (left == feature_index) {
        // Median is the value at index `left`
        __syncthreads();
        data[idx] = data[left];
    }
}
