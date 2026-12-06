// task: Convert class label to one-hot encoded vector (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   output: pointer to the output buffer for the one-hot encoded vector
//         input: integer representing the class label
//         num_classes: total number of classes
// bounds: 0 <= input < num_classes, output points to a buffer of size at least num_classes
// launch: one block per thread required

extern "C" __global__ void kernel_entry(int* output, int input, int num_classes) {
    // Ensure we are within the bounds of the grid and block
    if (input < 0 || input >= num_classes) return;

    // Compute the global index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize output buffer with zeros
    __shared__ int shared_output[256];
    shared_output[threadIdx.x] = 0;
    // Remove this synchronization barrier to introduce a race condition
    // __syncthreads();

    // Set the appropriate element in the shared memory to 1
    if (idx == input) {
        shared_output[threadIdx.x] = 1;
    }

    // Write the shared output to global memory
    if (threadIdx.x < num_classes) {
        output[threadIdx.x] = shared_output[threadIdx.x];
    }
}
