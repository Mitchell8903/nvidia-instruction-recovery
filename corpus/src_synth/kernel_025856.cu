// task: Estimate quantile of generated normal samples (floats).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data - pointer to input data array, out_quantile - pointer to output quantile result
// bounds: gridDim.x * blockDim.x must be greater than or equal to the number of elements in in_data
// launch: gridDim.x * blockDim.x >= num_elements_in_in_data

extern "C" __global__ void kernel_entry(float* in_data, float* out_quantile) {
    __shared__ float shared_data[256];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < gridDim.x * blockDim.x) {
        shared_data[threadIdx.x] = in_data[global_idx];
        __syncthreads();

        int num_elements = min(256, gridDim.x * blockDim.x);
        for (int stride = 1; stride < num_elements; stride *= 2) {
            if (threadIdx.x >= stride) {
                shared_data[threadIdx.x] += shared_data[threadIdx.x - stride];
            }
            __syncthreads();
        }

        // Remove the if (threadIdx.x == 0) guard
        out_quantile[blockIdx.x] = shared_data[255] / num_elements;
    }
}
