// task: Aggregate CDS losses across portfolio (double, atomic reduction to global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   loss_data: pointer to device array of double values representing individual CDS losses
//         num_instruments: number of instruments in the portfolio
// bounds: num_instruments is a positive integer and loss_data points to valid memory
// launch: grid-stride loop, 1 block, num_instruments threads

extern "C" __global__ void kernel_entry(double* loss_data, int num_instruments) {
    const int tid = threadIdx.x;
    if (tid >= num_instruments) return;

    double local_loss = loss_data[tid];

    // Reduce local losses using a grid-stride loop
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            local_loss += __shfl_down_sync(0xFFFFFFFF, local_loss, stride);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (tid == 0) loss_data[0] = local_loss;  // Original line

    loss_data[tid + 1] = local_loss;  // Out-of-bounds write
}
