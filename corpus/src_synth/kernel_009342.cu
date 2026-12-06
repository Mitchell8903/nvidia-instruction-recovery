// task: Compute CpG island density for genomic regions, `float` output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   char* data - input DNA sequence, short* cpg_flags - flags indicating C or G at each position, int len - length of DNA sequence
// bounds: 0 <= pos < len for all accesses to data and cpg_flags
// launch: grid-stride loop; assume power-of-two block size

__device__ float calculateCpGIslandDensity(int start, int end, const char* data, const short* cpg_flags) {
    float count = 0.0f;
    for (int pos = start; pos < end; ++pos) {
        if (data[pos] == 'C' && cpg_flags[pos] & 1) {
            count += 1.0f;
        }
        if (data[pos] == 'G' && cpg_flags[pos] & 2) {
            count += 1.0f;
        }
    }
    return count / float(end - start);
}

extern "C" __global__ void kernel_entry(char* data, short* cpg_flags, int len, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }

    const int block_size = blockDim.x;
    extern __shared__ char block_data[];
    extern __shared__ short block_cpg_flags[];

    // Load data into shared memory
    for (int i = 0; i < block_size; ++i) {
        int global_idx = idx + i;
        if (global_idx < len) {
            block_data[i] = data[global_idx];
            block_cpg_flags[i] = cpg_flags[global_idx];
        }
    }

    __syncthreads();

    // Calculate CpG island density for the block
    float density = calculateCpGIslandDensity(0, block_size, block_data, block_cpg_flags);

    // Introduce barrier divergence: only some threads participate in the reduction
    if (threadIdx.x < block_size / 2) {
        __syncthreads();
    }

    // Reduce across threads in the block
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            density += __shfl_down_sync(0xFFFFFFFF, density, stride);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = density;
    }
}
