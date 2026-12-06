// task: Generate CRC checksum for `int` watermark data before embedding.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   watermark_data: input int array; n_elements: number of elements in array
// bounds: n_elements > 0, watermark_data is valid for [0, n_elements)
// launch: grid-stride loop with at least one block

__device__ unsigned crc32(unsigned data) {
    unsigned crc = 0xFFFFFFFF;
    static const unsigned table[16] = {
        0x00000000, 0x77073096, 0xee0e612c, 0x990951ba,
        0x076dc419, 0x706af48f, 0xe963a535, 0x9e6495a3,
        0x0edb8832, 0x79dcb8a4, 0xe0d5e91e, 0x97d2d988,
        0x09b64c2b, 0x7eb17cbd, 0xe7b82d37, 0x90bf1da1
    };
    
    for (int i = 31; i >= 0; --i) {
        if ((crc & 0x80000000U) != 0) crc = (crc << 1) ^ 0xEDB88320;
        else                          crc = crc << 1;
        crc ^= (data >> i) & 1;
    }
    
    return crc ^ 0xFFFFFFFF;
}

extern "C" __global__ void kernel_entry(const int* watermark_data, unsigned* checksums, int n_elements) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n_elements) { // Changed from < to <=
        unsigned data = watermark_data[index]; // Unchanged
        unsigned crc = crc32(data); // Unchanged
        checksums[index] = crc; // Unchanged
    }
}
