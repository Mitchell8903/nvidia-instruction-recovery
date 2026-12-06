// task: Filter int32 column using a custom predicate function pointer passed as argument.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input array to filter, size: number of elements in data, predicate: pointer to custom predicate function, output: output array for filtered results
// bounds: 0 <= i < size, 0 <= j < size (where j is the index of the next element in the output array)
// launch: grid-stride loop with dynamic shared memory if needed

extern "C" __global__ void kernel_entry(int* data, int size, bool (*predicate)(int), int* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size && predicate(data[idx])) { // Injection: change "<" to "<="
        output[threadIdx.x] = data[idx];
    }
}
