// task: MSD Radix sort floats (recursive, IEEE 754, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - float array to sort, n - number of elements in the array
// bounds: n must be a power of two
// launch: grid size: (1), block size: (block_size)

extern "C" __global__ void kernel_entry(float* data, int n) {
    extern __shared__ char shared_memory[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int index = bid + tid;

    if (index >= n) return; // Removed bounds guard for out-of-bounds write

    float value = data[index];
    unsigned bits = *reinterpret_cast<unsigned*>(&value);

    // Sort keys in the range [0, 256)
    int key = (bits >> 24) & 0xFF;
    unsigned* shared_keys = reinterpret_cast<unsigned*>(shared_memory);
    int local_id = tid % blockDim.x;

    if (local_id < blockDim.x / 4) {
        shared_keys[tid] = key;
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && local_id + stride < blockDim.x) {
            if (shared_keys[local_id] > shared_keys[local_id + stride]) {
                unsigned temp = shared_keys[local_id];
                shared_keys[local_id] = shared_keys[local_id + stride];
                shared_keys[local_id + stride] = temp;
            }
        }
        __syncthreads();
    }

    if (tid < blockDim.x / 4) {
        data[index] = value;
    }
}
