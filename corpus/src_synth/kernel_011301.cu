// task: Compute checksum for a block of int8 data using __popc for simple parity.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data, len: number of elements in data
// bounds: data must be aligned to 4 bytes, len > 0
// launch: grid size and block size should be chosen such that len <= blockDim.x * gridDim.x

__device__ int popc_32(unsigned int x) {
    return __popc(x);
}

extern "C" __global__ void kernel_entry(char* data, unsigned int len) {
    extern __shared__ char shared_data[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int sh_idx = threadIdx.x;

    if (idx < len) {
        unsigned int val = *(unsigned int*)&data[idx];
        shared_data[sh_idx] = popc_32(val);
    } else {
        shared_data[sh_idx] = 0;
    }

    // Removed the __syncthreads() here to introduce WAR data race
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (threadIdx.x < s) {
    //         shared_data[sh_idx] += shared_data[sh_idx + s];
    //     }
    //     __syncthreads();
    // }

    if (threadIdx.x == 0) {
        data[idx] = shared_data[0];
    }
}
