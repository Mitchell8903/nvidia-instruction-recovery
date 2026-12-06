// task: Extract and correct `int` watermark using a Hamming code (7,4) decoder.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input int values to decode, n_elements: number of elements in data, decoded_data: output array for decoded values
// bounds: n_elements is a positive integer, data contains valid Hamming code words
// launch: grid-stride loop over all elements

__device__ int hamming_decode(int word) {
    int p1 = (word >> 0) & 1;
    int p2 = (word >> 1) & 1;
    int p3 = (word >> 2) & 1;
    int d1 = (word >> 3) & 1;
    int d2 = (word >> 4) & 1;
    int d3 = (word >> 5) & 1;
    int d4 = (word >> 6) & 1;

    int e0 = p1 ^ p3 ^ d1 ^ d2 ^ d4;
    int e1 = p2 ^ p3 ^ d1 ^ d3 ^ d4;
    int e2 = p1 ^ p2 ^ d2 ^ d3 ^ d4;

    int error_bit = (e0 << 2) | (e1 << 1) | e2;
    if (error_bit == 0) {
        return word & 0xF; // no error, keep the data bits
    } else {
        return word ^ (1 << error_bit); // flip the error bit and keep the rest
    }
}

extern "C" __global__ void kernel_entry(int* data, int n_elements, int* decoded_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    decoded_data[idx] = hamming_decode(data[idx]); // OOB READ: change to data[idx + 1]
}
