// task: Generate manifest data for shipments (int, struct packing, batched).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - number of shipments, data - pointer to shipment data, output - pointer to output buffer
// bounds: N >= 1
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int N, const int* data, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Out-of-bounds read introduced here
        // Example operation: sum the shipment quantities
        int quantity = data[idx]; // Out-of-bounds read
        atomicAdd(output, quantity);
    }
}
