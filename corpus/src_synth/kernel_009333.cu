// task: Intersect two sets of genomic intervals.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a_ptr: Pointer to array of genomic intervals A
//         b_ptr: Pointer to array of genomic intervals B
//         a_size: Number of intervals in A
//         b_size: Number of intervals in B
//         output_ptr: Pointer to output array where intersections are stored
// bounds: a_ptr and b_ptr point to valid arrays of intervals, each interval is represented as two integers (start, end)
// launch: The number of blocks and threads must be such that every interval from A and B is processed

__device__ bool intersects(int start1, int end1, int start2, int end2) {
    return !(end1 < start2 || end2 < start1);
}

extern "C" __global__ void kernel_entry(const int* a_ptr, const int* b_ptr, size_t a_size, size_t b_size, int* output_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= a_size * b_size) {
        return;
    }

    size_t a_idx = idx / b_size;
    size_t b_idx = idx % b_size;

    int start_a = a_ptr[a_idx * 2];
    int end_a = a_ptr[a_idx * 2 + 1];
    int start_b = b_ptr[b_idx * 2];
    int end_b = b_ptr[b_idx * 2 + 1];

    if (intersects(start_a, end_a, start_b, end_b)) {
        output_ptr[idx] = 1; // WAW race here
    } else {
        output_ptr[idx] = 0; // WAW race here
    }
}
