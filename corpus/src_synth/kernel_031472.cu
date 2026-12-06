// task: Find min/max value in a grid property array (float, global reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   property_array - pointer to the input array of floats
// bounds: property_array points to a valid non-empty array with at least one element
// launch: grid size is determined by the number of elements in the array, block size should be small (e.g., 256)
extern "C" __global__ void kernel_entry(float* property_array, float* min_value, float* max_value) {
    extern __shared__ float shared_data[];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < gridDim.x * blockDim.x) {
        shared_data[tid] = property_array[gid];
    } else {
        shared_data[tid] = __int_as_float(0x7f800000); // Positive infinity
    }

    __syncthreads();

    // Reduce to find min and max in shared memory
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared_data[tid] = fminf(shared_data[tid], shared_data[tid + s]);
        }
        __syncthreads();
    }

    __shared__ float shared_min[32];
    __shared__ float shared_max[32];

    if (tid < 32) {
        shared_min[tid] = shared_data[tid]; // Remove the if check
        shared_max[tid] = shared_data[tid]; // Remove the if check
    }
    __syncthreads();

    for (unsigned int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_min[tid] = fminf(shared_min[tid], shared_min[tid + s]);
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    // Write results to global memory
    if (tid == 0) {
        *min_value = shared_min[0];
        *max_value = shared_max[0];
    }
}
