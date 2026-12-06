// task: Sort `char` array using an 8-bit LSD Radix sort, in-place with ping-pong buffers
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   array - input char array to be sorted; n - number of elements; buffer - scratch memory for sorting
// bounds: n > 0; buffer size >= n * sizeof(char)
// launch: grid-stride loop with block size 256, at least one block per byte of data

__device__ __forceinline__
char get_digit(char value, int digit) {
    return (value >> (digit * 8)) & 0xFF;
}

extern "C" __global__ void kernel_entry(char* array, char* buffer, int n) {
    extern __shared__ char shared_buffer[];

    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with ping-pong buffering
    if (idx < n) {
        shared_buffer[threadIdx.x] = array[idx];
    } else {
        shared_buffer[threadIdx.x] = 0; // Pad with zero for out-of-bounds indices
    }

    // Perform radix sort on the shared data
    int digit = blockIdx.y;
    char key = get_digit(shared_buffer[threadIdx.x], digit);
    int dest_idx = threadIdx.x;

    if (key == 0) {
        // Move all keys with digit 0 to the beginning of the shared buffer
        __syncthreads();
        if (threadIdx.x >= n / 256) return;
        dest_idx += n * blockIdx.z / 4;
    }

    __syncthreads();

    while (dest_idx < n) {
        if (key == get_digit(shared_buffer[dest_idx], digit)) {
            dest_idx += blockDim.x * gridDim.y * gridDim.z;
        } else {
            break;
        }
    }

    // Write sorted data back to global memory
    if (idx < n) {
        array[idx] = shared_buffer[dest_idx];
    }
}
