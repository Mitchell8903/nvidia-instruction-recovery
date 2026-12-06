// task: Counting sort key-value pairs (char key, float value, range 0-255)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   k_in: input keys (char), v_in: input values (float), k_out: output keys (char), v_out: output values (float)
// bounds: 0 <= key_in[i] <= 255 for all i
// launch: grid stride loop, max block size 256

__device__ float atomicMax(float* address, float value) {
    int *address_as_i = (int*)address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        if (value <= __int_as_float(assumed)) break;
        old = atomicCAS(address_as_i, assumed, __float_as_int(value));
    } while (assumed != old);
    return __int_as_float(old);
}

extern "C" __global__ void kernel_entry(char* k_in, float* v_in, char* k_out, float* v_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 256) {
        char key = k_in[idx];
        float value = v_in[idx];
        
        // Find the max value for the current key
        __shared__ float shared_max[256];
        int tid = threadIdx.x;
        shared_max[tid] = (tid == key) ? value : -1.0f;  // Removed if condition to cause WAW race
        __syncthreads();
        
        float max_value = atomicMax(&shared_max[0], shared_max[tid]);
        
        // Output the result
        k_out[idx] = key;
        v_out[idx] = max_value;
    }
}
