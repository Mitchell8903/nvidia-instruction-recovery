// task: Find VaR percentile (float, from pre-sorted array)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: float array of sorted values
// bounds: data is not empty
// launch: grid-stride loop with uniform block size

__device__ float linear_interpolate(float low, float high, float fraction) {
    return low + (high - low) * fraction;
}

extern "C" __global__ void kernel_entry(const float* data, int n, float percentile, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int lower_bound = 0;
        int upper_bound = n - 1;
        
        while (lower_bound <= upper_bound) {
            int mid = (lower_bound + upper_bound) / 2;
            if (data[mid] < percentile) {
                lower_bound = mid + 1;
            } else {
                upper_bound = mid - 1;
            }
        }
        
        float fraction = (percentile - data[upper_bound]) / (data[lower_bound] - data[upper_bound]);
        float interpolated_value = linear_interpolate(data[upper_bound], data[lower_bound], fraction);
        
        result[idx + 1] = interpolated_value; // Shifted write index by +1
    }
}
