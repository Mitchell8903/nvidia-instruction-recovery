// task: Simpson's 1/3 Rule for float Gaussian-like function (exp(-x^2)) with shared memory reduction with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_start: start of the interval, x_end: end of the interval, num_points: number of points in the interval, result_ptr: pointer to store the result
// bounds: num_points must be even and greater than 2
// launch: gridDim.x * blockDim.x must be equal to (num_points + 1) / 2

__device__ float gaussian(float x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(float* result_ptr, float x_start, float x_end, int num_points) {
    const int num_intervals = (num_points - 1) / 2;
    const float dx = (x_end - x_start) / num_intervals;
    
    extern __shared__ float shared_data[];
    float local_sum = 0.0f;
    
    for (int interval_idx = blockIdx.x * blockDim.x + threadIdx.x; interval_idx < num_intervals; interval_idx += gridDim.x * blockDim.x) {
        const float x1 = x_start + interval_idx * dx;
        const float x2 = x1 + dx / 3.0f;
        const float x3 = x1 + 2.0f * dx / 3.0f;
        
        local_sum += gaussian(x1);
        local_sum += 4 * gaussian(x2);
        local_sum += gaussian(x3);
    }
    
    shared_data[threadIdx.x] = local_sum; // Remove or weaken the bounds guard here
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        *result_ptr = dx / 3.0f * shared_data[0];
    }
}
