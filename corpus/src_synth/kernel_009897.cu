// task: Compute protein-level quantification by summing reporter ion intensities using `coop_group::multi_grid` (float, `coop_group::multi_grid`)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   report_data - pointer to float array containing reporter ion intensities
// bounds: report_data size is a multiple of blockDim.x * gridDim.x
// launch: at least 1 block, any number of threads per block

extern "C" __global__ void kernel_entry(float* report_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_sum = 0.0f;

    // Grid-stride loop to process the data
    for (int i = idx; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
        if (i < gridDim.x * blockDim.x) {
            local_sum += report_data[i];
        }
    }

    // Removed __syncthreads() here to introduce WAR race
    // __syncthreads();

    // Reduction within a block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, stride);
        }
        __syncthreads();
    }

    // Write the result for this block to shared memory
    extern __shared__ float sdata[];
    int sidx = threadIdx.x;
    if (sidx < blockDim.x) {
        sdata[sidx] = local_sum;
    }
    __syncthreads();

    // Block reduction and write the final sum to global memory
    if (sidx == 0) {
        for (int i = blockDim.x / 2; i > 32; i >>= 1) {
            if (sidx < i) {
                sdata[sidx] += sdata[sidx + i];
            }
            __syncthreads();
        }

        // Final reduction within the first 32 threads
        for (int i = 16; i > 0; i >>= 1) {
            if (sidx < i) {
                sdata[sidx] += sdata[sidx + i];
            }
            __syncthreads();
        }

        for (int i = 8; i > 0; i >>= 1) {
            if (sidx < i) {
                sdata[sidx] += sdata[sidx + i];
            }
            __syncthreads();
        }

        for (int i = 4; i > 0; i >>= 1) {
            if (sidx < i) {
                sdata[sidx] += sdata[sidx + i];
            }
            __syncthreads();
        }

        for (int i = 2; i > 0; i >>= 1) {
            if (sidx < i) {
                sdata[sidx] += sdata[sidx + i];
            }
            __syncthreads();
        }

        if (sidx < 1) {
            report_data[blockIdx.x * blockDim.x] = sdata[0];
        }
    }
}
