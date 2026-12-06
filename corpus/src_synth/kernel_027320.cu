// task: Decode 8x8 block of RLE-encoded coefficients (zero run-length coding, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   encoded_data: pointer to the RLE-encoded data
// bounds: gridDim.x * blockDim.x = number of encoded elements
// launch: 1D launch with grid size equal to the number of encoded elements divided by block size

extern "C" __global__ void kernel_entry(const int* encoded_data, int* decoded_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= encoded_data[0]) { // header: number of zero runs
        decoded_data[idx] = 0;
    } else {
        long long run_start = encoded_data[0];
        long long run_length = encoded_data[1];
        long long value = encoded_data[2];
        
        if (idx <= run_start + run_length) {
            decoded_data[idx] = value;
        }
        
        for (long long i = 3; i <= gridDim.x * blockDim.x; i += blockDim.x) { // changed from < to <=
            run_start += encoded_data[i];
            run_length = encoded_data[i + 1];
            value = encoded_data[i + 2];
            
            if (idx <= run_start + run_length) {
                decoded_data[idx] = value;
                break;
            }
        }
    }
}
