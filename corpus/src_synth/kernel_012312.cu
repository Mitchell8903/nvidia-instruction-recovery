// task: Test if two sets of int key-value pairs are equal based on keys.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   devKeys1: pointer to first set of keys
//         devVals1: pointer to first set of values
//         devKeys2: pointer to second set of keys
//         devVals2: pointer to second set of values
//         count1: number of key-value pairs in the first set
//         count2: number of key-value pairs in the second set
// bounds: The two sets are guaranteed to have unique keys within their respective ranges.
// launch: Launch with gridDim.x = (count1 + blockDim.x - 1) / blockDim.x
//         Block size should be small enough to fit within shared memory limits

__device__ bool keyEqual(int key1, int key2) {
    return key1 == key2;
}

__device__ bool valueEqual(float val1, float val2) {
    // Use a small epsilon for floating point comparison
    const float epsilon = 0.00001f;
    return fabs(val1 - val2) < epsilon;
}

extern "C" __global__ void kernel_entry(int* devKeys1, float* devVals1, int* devKeys2, float* devVals2, int count1, int count2, char* result) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= count1 || index >= count2) {
        return;
    }

    __shared__ bool sharedResult;
    sharedResult = keyEqual(devKeys1[index], devKeys2[index]);

    // Removed __syncthreads() here
    sharedResult = valueEqual(devVals1[index], devVals2[index]) && sharedResult;

    if (threadIdx.x == 0) {
        result[blockIdx.x] = sharedResult ? 'Y' : 'N';
    }
}
