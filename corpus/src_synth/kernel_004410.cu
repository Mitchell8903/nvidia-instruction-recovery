// task: LSD Radix sort integers (in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsize = blockDim.x;

    __shared__ int shared[256];

    if (tid < size) {
        shared[tid] = data[tid];
    }
    // Removed the sync here
    // __syncthreads();

    int count[256] = {0};
    for (int i = tid; i < size; i += bsize * 256) {
        const int index = i + bid * 256;
        if (index < size) {
            count[shared[index]]++;
        }
    }
    __syncthreads();

    int offset = 0;
    for (int i = 0; i < 256; ++i) {
        int temp = count[i];
        count[i] = offset;
        offset += temp;
    }

    if (tid < size) {
        const int index = bid * 256 + tid;
        int value = shared[index];
        data[count[value]] = value;
    }
}
