// task: Calculate isotopic purity of reporter ions in `double` precision (double, subtraction, division)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   reporter_data: pointer to array of reporter ion intensities (double)
// bounds: gridDim.x * blockDim.x must not exceed number of reporter ions
// launch: 1 block per reporter ion, at least 256 threads per block
extern "C" __global__ void kernel_entry(double* reporter_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Example isotopic purity calculation: sum of squares / total intensity squared
    double sum_squares = 0.0;
    for (long long i = idx; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
        sum_squares += reporter_data[i] * reporter_data[i];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    if (threadIdx.x == 0) {
        double total_intensity = 0.0;
        for (long long i = idx; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
            total_intensity += reporter_data[i];
        }
        total_intensity *= total_intensity;

        if (total_intensity > 0.0) {
            reporter_data[idx] = sum_squares / total_intensity;
        } else {
            reporter_data[idx] = 0.0; // Avoid division by zero
        }
    }

    __syncthreads();
}
