// task: Sum reduction over a circular buffer region of float data
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float atomicMinF(float* address, float val) {
    int* address_as_i = (int*)address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        if(val < __int_as_float(assumed)) {
            old = atomicCAS(address_as_i, assumed, __float_as_int(val));
        } else break;
    } while(old != assumed);
    return __int_as_float(old);
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    extern __shared__ float sdata[];

    if(tid < size) {
        sdata[tid] = input[tid];
    } else {
        sdata[tid] = 0.0f;
    }
    // Removed the __syncthreads() here to introduce a WAR race
    for(int s = bsz / 2; s > 0; s >>= 1) {
        if(tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        // Added a misplaced synchronization barrier
        __syncthreads();
    }

    if(tid == 0) {
        input[bid * bsz] = sdata[0];
    }
}
