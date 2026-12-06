// task: Sort `float` array by custom key-value struct: `{unsigned int index; float value;}` by `value`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to array of custom key-value structs, size: number of elements
// bounds: none
// launch: grid-stride loop with dynamic parallelism if needed

struct KeyValue {
    unsigned int index;
    float value;
};

extern "C" __global__ void kernel_entry(KeyValue* input, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    // Perform a simple bubble sort
    for (int i = tid; i < size - 1; ++i) {
        __syncthreads();
        if (input[i].value > input[i + 1].value) {
            KeyValue temp = input[i];
            input[i] = input[i + 1]; // WAW race here
            input[i + 1] = temp;
        }
    }

    // Ensure all threads have finished
    __syncthreads();

    // Optionally, perform a final pass to bubble up the smallest element
    if (tid == 0) {
        for (int i = size - 2; i >= tid; --i) {
            __syncthreads();
            if (input[i].value > input[i + 1].value) {
                KeyValue temp = input[i];
                input[i] = input[i + 1]; // WAW race here
                input[i + 1] = temp;
            }
        }
    }

    // Ensure all threads have finished
    __syncthreads();
}
