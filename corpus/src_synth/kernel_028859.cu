// task: Raster compute value distribution (float, cumulative histogram)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* counts, int num_elements, int num_bins) {
    __shared__ float shared[256];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        float value = input[index];
        int bin_index = __float2int_rn(value / num_bins);
        if (bin_index >= 0 && bin_index < num_bins) {
            counts[bin_index] += 1; // WAW race here
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        shared[threadIdx.x] = counts[0];
        for (int i = 1; i < num_bins; ++i) {
            shared[threadIdx.x] += counts[i];
        }
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (threadIdx.x < s) {
                shared[threadIdx.x + s] += shared[threadIdx.x];
            }
        }

        if (threadIdx.x == 0) {
            output[blockIdx.x] = shared[0];
        }
    }
}
