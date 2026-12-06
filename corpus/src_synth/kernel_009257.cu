// task: Convert packed 2-bit DNA to FASTA format in global memory.
// injection_type: raw_data_race

// args:   input_data (char*): Pointer to packed 2-bit DNA data
// bounds: gridDim.x * blockDim.x must be at least the length of input_data
// launch: One block per thread, threads in block correspond to each byte of input

#include <cuda_runtime.h>

__device__ char decode_base(char packed) {
    if (packed == 0) return 'A';
    else if (packed == 1) return 'C';
    else if (packed == 2) return 'G';
    else return 'T';
}

extern "C" __global__ void kernel_entry(char* output_data, const char* input_data, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        char packed = input_data[idx / 2]; // Read shared/global memory
        char base = decode_base((idx % 2 == 0) ? (packed >> 6) : ((packed >> 4) & 3));
        output_data[idx] = base; // Write to global memory
    }
}
