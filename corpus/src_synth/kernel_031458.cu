// task: Calculate average saturation in producers (float, reduction per well)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *saturations - input array of saturations, size is num_wells
// bounds: num_wells > 0
// launch: grid_size * block_size >= num_wells

__device__ float reduce_saturation(float value) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    s_data[tid] = value;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float *saturations, float *averages, int num_wells) {
    int well_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (well_id >= num_wells) return;

    float local_sum = 0.0f;
    for (int i = well_id; i < num_wells; i += gridDim.x * blockDim.x) {
        local_sum += saturations[i];
    }

    float reduced_sum = reduce_saturation(local_sum);
    if (threadIdx.x == 0) {
        averages[blockIdx.x] = reduced_sum;
    }
}
