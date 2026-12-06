// task: General: Broadcast a scalar float value to an array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   value: the scalar float value to broadcast, dest: the destination array, size: the number of elements in the array
// bounds: value is a single float, dest is a pointer to an array of at least size floats, size is a positive integer
// launch: grid-stride loop over dest

extern "C" __global__ void kernel_entry(float value, float* dest, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        // Missing __syncthreads() here
        dest[idx] = value;  // Race condition: thread A writes before thread B has finished reading the old value
    }
}
