// task: Sort `unsigned long long` array out-of-place using LSD Radix sort with global histograms
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned long long getDigit(unsigned long long number, int digit) {
    return (number >> (digit * 8)) & 0xFF;
}

extern "C" __global__ void kernel_entry(const unsigned long long* input_ptr, unsigned long long* output_ptr, size_t size) {
    extern __shared__ unsigned int shared_histogram[];
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    const int warp_id = thread_id / 32;
    const int lane_id = thread_id % 32;

    unsigned long long input_value = 0;
    if (thread_id < size) {
        input_value = input_ptr[thread_id];
    }

    // Initialize shared histogram
    shared_histogram[lane_id] = 0;
    __syncthreads();

    for (int digit = 0; digit <= sizeof(unsigned long long); ++digit) { // Modified to introduce OOB read
        unsigned int local_histogram[256] = {0};
        input_value = input_ptr[thread_id];
        const unsigned char byte = getDigit(input_value, digit);
        atomicAdd(&local_histogram[byte], 1);

        // Reduce local histogram to shared histogram
        for (int i = 8; i > 0; i >>= 1) {
            __syncthreads();
            if (lane_id < i) {
                local_histogram[lane_id + i] += local_histogram[lane_id];
            }
        }

        // Prefix sum in shared histogram
        __syncthreads();
        for (int i = 1; i < 256; ++i) {
            shared_histogram[i] += shared_histogram[i - 1];
        }

        // Write back to global memory
        const unsigned char byte_value = getDigit(input_value, digit);
        if (thread_id < size && lane_id == 0) {
            output_ptr[shared_histogram[byte_value]] = input_value;
        }
    }

    __syncthreads();
}
