// task: Sort `double` key-long long value pairs using a stable iterative merge sort
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: Pointer to the input array of double keys
//         values: Pointer to the input array of long long values
//         output_keys: Pointer to the output array for sorted keys
//         output_values: Pointer to the output array for sorted values
// bounds: keys and values are of equal length, at least 1 element
// launch: grid size is 1 block per segment, block size depends on segment size
extern "C" __global__ void kernel_entry(double* keys, long long* values, double* output_keys, long long* output_values) {
    const int tid = threadIdx.x;
    const int seg_size = blockDim.x * gridDim.x;

    __shared__ double shared_keys[512];
    __shared__ long long shared_values[512];

    // Load data into shared memory
    if (tid < seg_size) {
        shared_keys[tid] = keys[tid];
        shared_values[tid] = values[tid];
    }
    __syncthreads();

    // Perform merge sort on the data in shared memory
    for (int s = 1; s < seg_size; s *= 2) {
        int index = tid * s;
        if (index + s < seg_size) {
            double key1 = shared_keys[index];
            long long value1 = shared_values[index];
            double key2 = shared_keys[index + s];
            long long value2 = shared_values[index + s];

            if (key1 <= key2 || (key1 == key2 && value1 <= value2)) {
                // WAW race introduced here
                shared_keys[index] = key1;
                shared_values[index] = value1;
            } else {
                // WAW race introduced here
                shared_keys[index] = key2;
                shared_values[index] = value2;
            }
        }
        __syncthreads();
    }

    // Store the sorted data back to global memory
    if (tid < seg_size) {
        output_keys[tid] = shared_keys[tid];
        output_values[tid] = shared_values[tid];
    }
}
