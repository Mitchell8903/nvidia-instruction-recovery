// task: Short-circuit current calculation for asymmetrical faults (cdouble using sequence networks)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_in: input data array, float* [in]
//         data_out: output data array, float* [out]
//         fault_mask: fault mask indicating asymmetrical faults, unsigned char* [in]
//         num_elements: number of elements to process, int [in]
// bounds: 0 <= i < num_elements
// launch: grid-stride loop; num_blocks * block_size >= num_elements

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, unsigned char* fault_mask, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) { // Out-of-bounds READ here
        float current = data_in[idx]; // Potential out-of-bounds read
        if ((fault_mask[idx] & 0x01) != 0) {
            data_out[idx] = 0.0f; // Short-circuit for asymmetrical faults
        } else {
            // Perform normal calculation here
            data_out[idx] = current * 2.0f;
        }
    }
}
