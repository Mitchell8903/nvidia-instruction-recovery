// task: Raster zonal mean calculation (float, atomics, pre-assigned zones)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input data array of floats, zone_info: zone assignment array of ints, output: output mean array of floats, num_elements: number of elements in the arrays
// bounds: data and zone_info must be at least as large as num_elements, output must have enough space for unique zones
// launch: grid size should match the number of unique zones, block size can be chosen based on warp size

__device__ float calculate_mean(float* data, int* zone_info, long long start_idx, long long end_idx) {
    extern __shared__ float shared_data[];

    const long long num_elements = end_idx - start_idx;
    if (threadIdx.x >= num_elements) return 0.0f;

    long long global_idx = start_idx + threadIdx.x;
    int zone_id = zone_info[global_idx];
    
    // Bounds check for shared memory
    if (threadIdx.x < blockDim.x) {
        shared_data[threadIdx.x] = data[global_idx];
    }
    
    float sum = 0.0f;
    long long count = 0;
    for (long long i = threadIdx.x; i < num_elements; i += blockDim.x) {
        if (zone_info[start_idx + i] == zone_id) {
            sum += shared_data[i]; // Removed __syncthreads() here
            count++;
        }
    }

    return sum / count;
}

extern "C" __global__ void kernel_entry(float* data, int* zone_info, float* output, long long num_elements, long long unique_zones) {
    const long long start_idx = blockIdx.x * blockDim.x;
    const long long end_idx = min(start_idx + blockDim.x, num_elements);

    float mean = calculate_mean(data, zone_info, start_idx, end_idx);
    
    // Bounds check for output array
    if (blockIdx.x < unique_zones) {
        atomicAdd(&output[blockIdx.x], mean); // Removed __syncthreads() here
    }
}
