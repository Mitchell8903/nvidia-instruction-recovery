// task: Convert one-hot encoded vector to class label (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - pointer to the one-hot encoded vector, length - number of elements in the vector
// bounds: input is a valid pointer, length is positive
// launch: grid-stride loop with no assumptions on block size
extern "C" __global__ void kernel_entry(int* input, int length, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        for (int i = 0; i <= length; ++i) { // Change to if (i <= length)
            if (input[idx * length + i] == 1) {
                output[idx] = i;
                break;
            }
        }
    }
}
