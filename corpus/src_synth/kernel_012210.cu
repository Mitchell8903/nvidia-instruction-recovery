// task: Cardinality of a fixed-size int array using a boolean presence array.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr: input integer array; presences: boolean presence array, same size as arr
// bounds: arr and presences are non-null, have equal length n
// launch: grid-stride loop over all elements of arr

extern "C" __global__ void kernel_entry(const int* arr, const bool* presences, int* count) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    __shared__ int shared_count[1];
    if (threadIdx.x == 0) shared_count[0] = 0;
    __syncthreads();

    for (long long i = index; i < n; i += n) {
        if (presences[i]) {
            atomicAdd(count, 1);
        }
    }

    // Removed the first __syncthreads()
    if (threadIdx.x == 0) atomicAdd(shared_count, *count);

    *count = shared_count[0];
}
