// task: Reduction to find last set bit position (LSB) for 1D `unsigned int` array
// injection_type: waw_data_race

// args:   data: input array of unsigned integers; n: number of elements in the array
// bounds: n > 0, data is not null
// launch: grid size (n + 255) / 256, block size 256

#include <cuda_runtime.h>

__device__ int find_lsb(unsigned int value) {
    int pos = 31;
    if ((value & 0x0000FFFF) == 0) { pos -= 16; value >>= 16; }
    if ((value & 0x000000FF) == 0) { pos -= 8;  value >>= 8;  }
    if ((value & 0x0000000F) == 0) { pos -= 4;  value >>= 4;  }
    if ((value & 0x00000003) == 0) { pos -= 2;  value >>= 2;  }
    if ((value & 0x00000001) == 0) { pos -= 1;  value >>= 1;  }
    return pos;
}

extern "C" __global__ void kernel_entry(unsigned int *data, int *result, int n) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Find LSB of the current element
    int lsb_pos = find_lsb(data[tid]);

    // Reduce across threads in a block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            lsb_pos = max(lsb_pos, lsb_pos + s);
        }
    }

    // Write the result to shared memory
    extern __shared__ int s_result[];
    s_result[tid] = lsb_pos;  // WAW race injection: non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    __syncthreads();

    // Reduce across blocks (using only one thread per block)
    if (tid == 0) {
        for (int i = blockDim.x / 2; i > 0; i >>= 1) {
            __syncthreads();
            if (tid < i) {
                s_result[tid] = max(s_result[tid], s_result[tid + i]);
            }
        }
        if (blockIdx.x == 0) {
            result[0] = s_result[0];
        }
    }
}
