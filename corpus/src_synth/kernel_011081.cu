// task: Compute histogram for int8 column (0-255 range) using atomic increments.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input int8 column, size: number of elements in the column
// bounds: size > 0
// launch: threads per block must be a power of two

__device__ void atomic_increment(int* hist, int index) {
    atomicAdd(hist + index, 1);
}

extern "C" __global__ void kernel_entry(const char* data, int* hist, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    const long long global_id = static_cast<long long>(bid) * bsz + tid;
    const long long step = gridDim.x * blockDim.x;

    for (long long i = global_id; i < size; i += step) {
        const int value = data[i];
        if (value >= 0 && value <= 255) {
            atomic_increment(hist, value);
        }
    }

    // Remove the syncthreads to introduce a RAW race
}
